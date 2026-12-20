"""Study controller for orchestrating optimization studies.

Modified by MME (MOD-136), see UPSTREAM.md: trials are reported through `_report_result`,
which sets result constraints and reports failures as infeasible COMPLETE trials (with the
reason) instead of FAIL, so the sampler learns to avoid them. On resume, baseline runs and
starting points already in the study are not run again.
"""

from __future__ import annotations

import copy
import logging
import time

import optuna
import optuna.integration
from optuna.samplers import (
    GPSampler,
    GridSampler,
    NSGAIISampler,
    RandomSampler,
    TPESampler,
)
from optuna.trial import TrialState

from ..execution.backends import ExecutionBackend, JobHandle
from ..logging.manager import CentralizedLogger
from .config import MetricsScrapingConfig, StudyConfig
from .outcomes import (
    constraint_values,
    failure_stand_in_values,
    report_constraints,
)
from . import quality as quality_check
from .parameters import EnvironmentParameter, ListParameter, RangeParameter
from .speculative import MIN_VLLM_VERSION, vllm_version_at_least
from .starting_points import enqueue_starting_points
from . import confirmation
# MME (MOD-137): diagnosis-driven rule trials (diagnosis/planner.py).
from ..diagnosis.planner import RULE, RULE_PARENT, RULE_VERDICT, FROZEN, Planner, noise_from_baselines
# MME (MOD-139): live progress for the UI (reporting/progress.py).
from ..reporting import progress
from .storage.postgres_utils import (
    create_database_if_not_exists,
    verify_database_connection,
)
from .storage.utils import StorageType, get_storage
from .trial import TrialConfig, TrialResult

logger = logging.getLogger(__name__)

TWO_HOURS_IN_SECONDS = 7200
POLL_RATE = 5


def _validate_speculative_vllm_version(config: StudyConfig) -> None:
    """Ensure installed vLLM meets the minimum version for speculative decoding."""
    spec = config.speculative_decoding
    if spec is None or not spec.enabled:
        return

    from ..utils.vllm_cli_parser import VLLMCLIParser

    parser = VLLMCLIParser()
    version = parser.get_vllm_version()
    min_str = ".".join(str(part) for part in MIN_VLLM_VERSION)
    if not vllm_version_at_least(version, MIN_VLLM_VERSION):
        raise RuntimeError(
            f"speculative_decoding requires vLLM >= {min_str} "
            f"(synthetic rejection sampling); installed version is {version!r}. "
            f"Upgrade with: pip install -U 'vllm>=0.20' "
            f"Or disable speculative_decoding in the study config."
        )
    logger.info(
        "speculative_decoding enabled (vLLM %s >= %s)",
        version,
        min_str,
    )


class StudyController:
    """Main orchestration controller for optimization studies."""

    def __init__(
        self, backend: ExecutionBackend, study: optuna.Study, config: StudyConfig
    ):
        self.backend: ExecutionBackend = backend
        self.study: optuna.Study = study
        self.config: StudyConfig = config
        self.active_trials: dict[str, JobHandle] = {}
        self.trial_objects: dict[int, optuna.Trial] = {}
        self.completed_trials: int = 0
        self.baseline_results: dict[
            int, list[float]
        ] = {}  # concurrency -> objective_values
        # MME: the quality check's reference answers and noise floor (core/quality.py)
        self._reference_answers: dict[str, str] | None = None
        self._noise_floor: float | None = None

    @staticmethod
    def get_study_identifier(study_name: str) -> str:
        """Get study identifier - now just returns the study name for consistency."""
        return study_name

    @classmethod
    def create_from_config(
        cls, backend: ExecutionBackend, config: StudyConfig, create_db: bool = False
    ) -> StudyController:
        """Create study controller with Optuna study from configuration."""
        # Handle database creation if requested and using PostgreSQL
        if create_db and config.database_url:
            try:
                logger.info("Checking database existence and creating if necessary...")
                db_created = create_database_if_not_exists(config.database_url)
                if db_created:
                    logger.info("Database created successfully")
                else:
                    logger.info("Database already exists")
            except Exception as e:
                logger.error(f"Failed to create database: {e}")
                raise RuntimeError(f"Database creation failed: {e}")

        # Verify database connection before proceeding (only if using PostgreSQL)
        if config.database_url and not verify_database_connection(config.database_url):
            if create_db:
                raise RuntimeError(
                    (
                        f"Cannot connect to database after creation attempt. "
                        f"Please check your database URL: {config.database_url}"
                    )
                )
            else:
                raise RuntimeError(
                    (
                        f"Cannot connect to database: {config.database_url}. "
                        f"Database may not exist. "
                        f"Use --create-db flag to create it automatically."
                    )
                )

        # Create sampler based on config
        sampler = cls._create_sampler(config)
        _validate_speculative_vllm_version(config)

        # Determine optimization directions for Optuna
        # (works for single and multi-objective)
        directions = config.optimization.optuna_directions
        storage, storage_type = get_storage(config)
        logger.info("Using %s storage for Optuna study", storage_type.name)
        if storage_type is StorageType.SQLITE:
            logger.info("Storage path: %s", config.storage_file)

        # Create Optuna study with appropriate load_if_exists behavior
        load_if_exists = (
            not config.use_explicit_name
        )  # For explicit names, fail if exists

        if config.use_explicit_name:
            logger.info(
                f"Creating new study with explicit name: "
                f"{config.study_name} (will fail if exists)"
            )
        else:
            logger.info(
                f"Creating study: {config.study_name} (will load existing if found)"
            )

        try:
            study = optuna.create_study(
                storage=storage,
                study_name=config.study_name,
                directions=directions,
                sampler=sampler,
                load_if_exists=load_if_exists,
            )
        except Exception as e:
            # Handle explicit name conflicts with helpful error messages
            if config.use_explicit_name and "already exists" in str(e).lower():
                raise RuntimeError(
                    f"Study '{config.study_name}' already exists. "
                    f"Options: \n"
                    f"  • Use 'auto-tune-vllm resume --config <config_file>' "
                    f"to continue the existing study\n"
                    f"  • Change the study name to create a new study\n"
                    f"  • Use 'prefix: {config.study_name}' instead of 'name' "
                    "for auto-generated unique names"
                )
            elif config.database_url and (
                "does not exist" in str(e).lower() or "database" in str(e).lower()
            ):
                raise RuntimeError(
                    f"Failed to create Optuna study. Database connection error: {e}. "
                    "Use --create-db flag to create the database automatically."
                )
            else:
                raise RuntimeError(f"Failed to create Optuna study: {e}")

        # Log study information
        logger.info(
            f"Created study: {config.study_name} "
            f"with {config.optimization.sampler} sampler"
        )
        logger.info(
            f"🔍 Study Name: {config.study_name} (use this name for log viewing)"
        )

        # Initialize logging infrastructure if configured
        log_database_url = None
        log_file_path = None

        if config.logging_config:
            log_database_url = config.logging_config.get("database_url")
            log_file_path = config.logging_config.get("file_path")

        # Default to main database if no specific logging config
        # and database is available
        if not log_database_url and not log_file_path and config.database_url:
            log_database_url = config.database_url
        elif not log_database_url and not log_file_path and not config.database_url:
            # No PostgreSQL available - enforce file logging mode
            log_file_path = f"./logs/{config.study_name}"
            logger.info(
                f"No PostgreSQL available - using file logging: {log_file_path}"
            )

        try:
            # Initialize CentralizedLogger
            CentralizedLogger(
                study_name=config.study_name,
                pg_url=log_database_url,
                file_path=log_file_path,
                log_level=config.logging_config.get("log_level", "INFO")
                if config.logging_config
                else "INFO",
            )

            # Provide appropriate log viewing instructions
            if log_file_path:
                logger.info(
                    f"📋 File logging enabled. Logs will be written to: {log_file_path}"
                )
                logger.info(
                    f"📋 View logs with: auto-tune-vllm logs "
                    f"--study-name {config.study_name} "
                    f"--log-path {log_file_path}"
                )
            elif log_database_url:
                logger.info(
                    f"📋 Database logging ready. View logs with: "
                    f"auto-tune-vllm logs --study-name {config.study_name} "
                    f"--database-url {log_database_url}"
                )

        except Exception as e:
            logger.warning(f"Failed to initialize logging infrastructure: {e}")
            if log_file_path:
                logger.info(
                    f"📋 To view file logs: auto-tune-vllm logs "
                    f"--study-name {config.study_name} "
                    f"--log-path {log_file_path}"
                )
            elif log_database_url:
                logger.info(
                    f"📋 To view logs: auto-tune-vllm logs "
                    f"--study-name {config.study_name} "
                    f"--database-url {log_database_url}"
                )
            else:
                logger.info(
                    "📋 Console logging only - no file or database logging configured"
                )

        return cls(backend, study, config)

    @classmethod
    def resume_from_config(
        cls, backend: ExecutionBackend, config: StudyConfig
    ) -> StudyController:
        """Resume an existing study from configuration. Fails if study doesn't exist."""
        # Verify database connection before proceeding (only if using PostgreSQL)
        if config.database_url and not verify_database_connection(config.database_url):
            raise RuntimeError(
                f"Cannot connect to database: {config.database_url}. "
                f"Please check your database connection."
            )

        # Create sampler based on config
        sampler = cls._create_sampler(config)
        _validate_speculative_vllm_version(config)

        storage, storage_type = get_storage(config, resume_study=True)

        logger.info("Using %s storage for resuming Optuna study", storage_type.name)
        if storage_type is StorageType.SQLITE:
            logger.info("Storage path: %s", config.storage_file)

        # Try to load existing study - this will fail if the study doesn't exist
        logger.info(f"Attempting to resume existing study: {config.study_name}")

        try:
            study = optuna.load_study(
                storage=storage, study_name=config.study_name, sampler=sampler
            )
        except Exception as e:
            # Provide helpful error messages for common resume failures
            if "not found" in str(e).lower() or "does not exist" in str(e).lower():
                raise RuntimeError(
                    f"Study '{config.study_name}' not found in storage. "
                    f"Options:\n"
                    f"  • Use 'auto-tune-vllm optimize --config <config_file>' "
                    f"to create a new study\n"
                    f"  • Verify the study name is correct\n"
                    f"  • Check that the storage location contains the study"
                )
            if config.database_url and (
                "database" in str(e).lower() or "connection" in str(e).lower()
            ):
                raise RuntimeError(
                    f"Failed to connect to database for resuming study: {e}. "
                    f"Please check your database connection."
                )
            raise RuntimeError(f"Failed to resume study '{config.study_name}': {e}")

        # Log study information
        logger.info(f"Successfully resumed study: {config.study_name}")
        logger.info(
            f"🔍 Study Name: {config.study_name} (use this name for log viewing)"
        )

        # Initialize logging infrastructure if configured (same as create_from_config)
        log_database_url = None
        log_file_path = None

        if config.logging_config:
            log_database_url = config.logging_config.get("database_url")
            log_file_path = config.logging_config.get("file_path")

        # Default to main database if no specific logging config
        # and database is available
        if not log_database_url and not log_file_path and config.database_url:
            log_database_url = config.database_url
        elif not log_database_url and not log_file_path and not config.database_url:
            # No PostgreSQL available - enforce file logging mode
            log_file_path = f"./logs/{config.study_name}"
            logger.info(
                f"No PostgreSQL available - using file logging: {log_file_path}"
            )

        try:
            # Initialize CentralizedLogger
            CentralizedLogger(
                study_name=config.study_name,
                pg_url=log_database_url,
                file_path=log_file_path,
                log_level=config.logging_config.get("log_level", "INFO")
                if config.logging_config
                else "INFO",
            )

            # Provide appropriate log viewing instructions
            if log_file_path:
                logger.info(
                    f"📋 File logging enabled. Logs will be written to: {log_file_path}"
                )
                logger.info(
                    f"📋 View logs with: auto-tune-vllm logs "
                    f"--study-name {config.study_name} "
                    f"--log-path {log_file_path}"
                )
            elif log_database_url:
                logger.info(
                    f"📋 Database logging ready. View logs with: "
                    f"auto-tune-vllm logs --study-name {config.study_name} "
                    f"--database-url {log_database_url}"
                )

        except Exception as e:
            logger.warning(f"Failed to initialize logging infrastructure: {e}")
            if log_file_path:
                logger.info(
                    f"📋 To view file logs: auto-tune-vllm logs "
                    f"--study-name {config.study_name} "
                    f"--log-path {log_file_path}"
                )
            elif log_database_url:
                logger.info(
                    f"📋 To view logs: auto-tune-vllm logs "
                    f"--study-name {config.study_name} "
                    f"--database-url {log_database_url}"
                )
            else:
                logger.info(
                    "📋 Console logging only - no file or database logging configured"
                )

        return cls(backend, study, config)

    @staticmethod
    def _create_search_space(
        config: StudyConfig,
    ) -> dict[str, list[int | float | str | bool]]:
        search_space = {}
        for param_name, param_config in config.parameters.items():
            if param_config.enabled:
                # Convert parameter config to grid search space
                if isinstance(param_config, ListParameter) or isinstance(
                    param_config, EnvironmentParameter
                ):
                    search_space[param_name] = param_config.options
                elif isinstance(param_config, RangeParameter):
                    values = []
                    min_val = param_config.min_value
                    max_val = param_config.max_value
                    step = param_config.step or 1

                    # Use integer-based generation for floats
                    # to avoid accumulation drift
                    if param_config.data_type == "float":
                        # Calculate number of steps and generate via multiplication
                        n_steps = int((max_val - min_val) / step) + 1
                        # Cap to reasonable grid size
                        n_steps = min(n_steps, 10000)
                        for i in range(n_steps):
                            val = min_val + (i * step)
                            if val > max_val:
                                break
                            # Round to avoid floating precision artifacts
                            values.append(round(val, 3))
                    else:
                        # Integer range - simple iteration
                        current = min_val
                        while current <= max_val:
                            values.append(current)
                            current += step
                            # Safety break for large ranges
                            if len(values) > 10000:
                                break
                    search_space[param_name] = values
                else:
                    search_space[param_name] = [True, False]  # Boolean

        return search_space

    @staticmethod
    def _create_sampler(config: StudyConfig) -> optuna.samplers.BaseSampler:
        """Create Optuna sampler from configuration."""
        sampler_name = config.optimization.sampler.lower()
        n_startup_trials = config.optimization.n_startup_trials
        n_trials = config.optimization.n_trials

        # Validate n_startup_trials < n_trials to ensure the sampler algorithm runs
        # This applies to all samplers with startup trials (TPE, GP, BoTorch)
        if n_startup_trials >= n_trials:
            suggestion = max(1, n_trials // 10)
            min_trials = n_startup_trials + 1
            msg = (
                f"n_startup_trials ({n_startup_trials}) must be less than "
                f"n_trials ({n_trials}). Otherwise all trials would be random. "
                f"Suggestion: Set n_startup_trials to {suggestion} "
                f"or increase n_trials to at least {min_trials}."
            )
            raise ValueError(msg)

        # Log sampler configuration
        logger.info(
            f"Creating {sampler_name.upper()} sampler "
            f"(n_startup_trials={n_startup_trials}, n_trials={n_trials})"
        )

        if sampler_name == "tpe":
            # TPESampler uses random sampling for first n_startup_trials
            return TPESampler(n_startup_trials=n_startup_trials)
        elif sampler_name == "random":
            # RandomSampler is always random, no startup trials concept
            return RandomSampler()
        elif sampler_name == "gp":
            # GPSampler uses random sampling for initial trials
            return GPSampler(n_startup_trials=n_startup_trials)
        elif sampler_name == "botorch":
            # BoTorchSampler uses random sampling for initial trials
            return optuna.integration.BoTorchSampler(n_startup_trials=n_startup_trials)
        elif sampler_name == "nsga2":
            # NSGA2 is a genetic algorithm, no startup trials concept
            return NSGAIISampler()
        elif sampler_name == "grid":
            # GridSampler is deterministic, no startup trials concept
            search_space = StudyController._create_search_space(config)
            grid_size = StudyController._calculate_grid_size(search_space)
            logger.info(
                f"Grid search space: {len(search_space)} parameters, "
                f"{grid_size} total combinations"
            )
            return GridSampler(search_space)
        else:
            raise NotImplementedError(
                f"Unknown sampler '{sampler_name}'. Supported samplers: "
                "tpe, random, gp, botorch, nsga2, grid"
            )

    @staticmethod
    def _calculate_grid_size(
        search_space: dict[str, list[int | float | str | bool]],
    ) -> int:
        """Calculate total grid search combinations."""
        size = 1
        for values in search_space.values():
            size *= len(values)
        return size

    def run_optimization(
        self,
        n_trials: int | None = None,
        max_concurrent_trials: int | None = None,
        poll_interval: float = 5.0,
    ) -> optuna.Study:
        """
        Run optimization study.

        Args:
            n_trials: Number of trials to run (overrides config)
            max_concurrent_trials: Maximum concurrent trials (None = unlimited)
            poll_interval: How often to poll for completed trials (seconds)

        Returns:
            Completed Optuna study
        """
        total_trials = n_trials or self.config.optimization.n_trials

        # Require explicit, positive concurrency specification
        if max_concurrent_trials is None:
            msg = (
                "❌ --max-concurrent-trials is required to prevent "
                "GPU memory conflicts!\n\n"
                "Add to your YAML config:\n"
                "  optimization:\n"
                "    max_concurrent_trials: 2  # Match your GPU count\n\n"
                "Or use CLI: --max-concurrent-trials 2"
            )
            raise ValueError(msg)
        if max_concurrent_trials < 1:
            raise ValueError("--max-concurrent-trials must be >= 1")

        max_concurrent_str = (
            max_concurrent_trials
            if max_concurrent_trials != float("inf")
            else "unlimited"
        )
        logger.info(
            f"Starting optimization: {total_trials} trials, "
            f"max concurrent: {max_concurrent_str}"
        )

        try:
            self._progress_total = total_trials  # MME (MOD-139): live progress
            # Run baseline trials first if configured
            if self.config.baseline and self.config.baseline.enabled:
                self._write_progress("baselines")
                self._run_baseline_trials()

            # MME: then the fixed starting points (e.g. GPU-15's settings), which the
            # sampler hands out before proposing its own.
            starting_points = getattr(self.config, "starting_points", None) or []
            # MME: on resume, don't queue a starting point the study already has.
            existing = {
                t.user_attrs.get("starting_point")
                for t in self.study.get_trials(deepcopy=False)
                if t.user_attrs.get("starting_point")
            }
            starting_points = [p for p in starting_points if p.name not in existing]
            if starting_points:
                enqueue_starting_points(self.study, starting_points, self.config.parameters)

            self._start_rule_phase()  # MME (MOD-137)

            while self.completed_trials < total_trials:
                # MME (MOD-137): rule phase over and no search wanted: stop here.
                if self._stop_after_rules() and not self.active_trials:
                    logger.info("Rule phase over and diagnosis.then_search is off: stopping")
                    break
                # Submit new trials up to concurrency limit
                self._submit_available_trials(
                    remaining_trials=total_trials
                    - self.completed_trials
                    - len(self.active_trials),
                    max_concurrent_trials=max_concurrent_trials,
                )

                # Poll for completed trials
                if self.active_trials:
                    newly_completed = self._collect_completed_trials()
                    self.completed_trials += newly_completed

                    if newly_completed > 0:
                        logger.info(
                            f"Progress: {self.completed_trials}/{total_trials} "
                            f"trials completed"
                        )

                self._write_progress()  # MME (MOD-139)
                # Sleep before next poll cycle
                time.sleep(poll_interval)

            # Wait for any remaining trials
            final_cleanup_attempts = 0
            max_cleanup_attempts = (
                60  # Prevent infinite loop (5 minutes at 5s intervals)
            )

            while self.active_trials and final_cleanup_attempts < max_cleanup_attempts:
                newly_completed = self._collect_completed_trials()
                self.completed_trials += newly_completed

                if newly_completed > 0:
                    logger.info(
                        f"Final cleanup: {self.completed_trials} trials completed"
                    )

                if not self.active_trials:
                    break

                final_cleanup_attempts += 1
                if final_cleanup_attempts % 12 == 0:  # Every minute
                    logger.warning(
                        f"Still waiting for {len(self.active_trials)} "
                        f"active trials to complete "
                        f"(attempt {final_cleanup_attempts}/"
                        f"{max_cleanup_attempts})"
                    )
                    logger.debug(f"Active trial IDs: {list(self.active_trials.keys())}")

                time.sleep(poll_interval)

            # If we hit the max attempts, log an error but continue
            if final_cleanup_attempts >= max_cleanup_attempts and self.active_trials:
                logger.error(
                    f"Timeout waiting for {len(self.active_trials)} "
                    f"active trials to complete. "
                    f"Forcing completion. "
                    f"Active trial IDs: {list(self.active_trials.keys())}"
                )
                self.active_trials.clear()  # Force clear to prevent infinite loop

            # MME: rerun baseline, starting points and the best trial to check the gains
            confirmation_config = getattr(self.config, "confirmation", None)
            if confirmation_config is not None and confirmation_config.enabled:
                self._run_confirmation()

            self._write_progress("done")  # MME (MOD-139)
            logger.info(f"Optimization completed: {self.completed_trials} trials")
            return self.study

        except KeyboardInterrupt:
            logger.warning(
                "!!! INTERRUPT SIGNAL RECEIVED - Initiating graceful shutdown !!!"
            )
            logger.info(
                f"Study interrupted with {len(self.active_trials)} "
                f"active trial(s). "
                f"Completed {self.completed_trials}/{total_trials} trials "
                f"before interrupt. "
            )
            if self.active_trials:
                logger.info(
                    f"Active trials being cleaned up: {list(self.active_trials.keys())}"
                )
            raise
        except Exception as e:
            logger.error(f"Optimization failed: {e}")
            raise
        finally:
            # Clean up all active trials before shutting down the backend
            try:
                if self.active_trials:
                    logger.info(
                        f"Initiating cleanup of {len(self.active_trials)} "
                        f"active trial(s)..."
                    )
                    logger.info(
                        "Communicating cleanup request to trial controllers "
                        "via backend..."
                    )
                else:
                    logger.info("No active trials to cleanup.")

                self.backend.cleanup_all_trials()
                logger.info("Trial cleanup completed successfully.")
            except Exception as cleanup_e:
                logger.error(f"Error during trial cleanup: {cleanup_e}")
            finally:
                logger.info("Shutting down execution backend...")
                self.backend.shutdown()
                logger.info("Backend shutdown complete.")

    def _submit_available_trials(
        self, remaining_trials: int, max_concurrent_trials: float
    ):
        """Submit new trials up to limits."""
        while remaining_trials > 0 and len(self.active_trials) < max_concurrent_trials:
            # MME (MOD-137): in the rule phase, one rule trial at a time, proposed from the
            # verdict of the last one.
            if getattr(self, "planner", None) is not None and not self.rule_phase_over:
                if self.rule_trial is not None:
                    return
                queued = self.study.get_trials(deepcopy=False, states=(TrialState.WAITING,))
                # Queued trials (starting points) go first; propose once the queue is empty.
                if not queued and not self._enqueue_rule_trial():
                    return
            if self._stop_after_rules():
                return
            trial = self.study.ask()

            # Check if these exact parameters have already been tried and failed
            if self._is_duplicate_trial(trial.params):
                log_msg = (
                    "Trial %d has duplicate parameters from a previous failed trial. "
                    "Skipping: %s"
                )
                logger.warning(log_msg, trial.number, trial.params)
                # Mark as failed immediately without running
                self.study.tell(
                    trial=trial.number,
                    values=None,
                    state=TrialState.FAIL,
                )
                continue  # Ask for another trial

            # Cache trial object for setting user attributes later
            self.trial_objects[trial.number] = trial

            trial_config = self._build_trial_config(trial)
            # Increasing the timeout for vLLM startup
            trial_config.vllm_startup_timeout = int(
                self.config.static_environment_variables.get(
                    "VLLM_STARTUP_TIMEOUT", 300
                )
            )

            # Check constraints before submitting trial
            if len(self.config.constraints) > 0:
                constraint_violated = self._check_constraints(trial_config.parameters)
                if constraint_violated:
                    logger.info(
                        "Trial %d violates constraints, pruning. Parameters: %s",
                        trial.number,
                        trial.params,
                    )
                    # Mark trial as pruned in Optuna
                    self.study.tell(trial.number, state=TrialState.PRUNED)
                    remaining_trials -= 1
                    continue

            try:
                job_handle = self.backend.submit_trial(trial_config)
                self.active_trials[trial_config.trial_id] = job_handle
                if RULE in trial.user_attrs:  # MME (MOD-137): wait for its verdict
                    self.rule_trial = trial.number
                self._write_progress()  # MME (MOD-139): show the trial as soon as it starts

                logger.info(
                    "Submitted trial %d with parameters: %s", trial.number, trial.params
                )
                remaining_trials -= 1

            except Exception as e:
                logger.error("Failed to submit trial %d: %s", trial.number, e)
                # Mark trial as failed in Optuna
                self.study.tell(
                    trial=trial.number,
                    values=None,
                    state=TrialState.FAIL,
                )  # Failed trial
                # Clean up cached trial object
                if trial.number in self.trial_objects:
                    del self.trial_objects[trial.number]
                break

    def _collect_completed_trials(self) -> int:
        """Collect completed trials and report results to Optuna."""
        if not self.active_trials:
            return 0

        # Poll for completed trials
        job_handles = list(self.active_trials.values())
        completed_results, _ = self.backend.poll_trials(job_handles)

        optimization_completed_count = 0

        for result in completed_results:
            logger.debug(f"Completed result: {result}")
            trial_id = result.trial_id

            # Remove from active trials
            if trial_id in self.active_trials:
                del self.active_trials[trial_id]

            # Report to Optuna (only for optimization trials)
            try:
                if (
                    result.trial_type == "optimization"
                    and result.trial_number is not None
                ):
                    self._set_trial_user_attributes(result.trial_number, result)

                    if self._report_result(result.trial_number, result):
                        logger.info(
                            "Trial %s completed successfully: %s",
                            trial_id,
                            result.objective_values,
                        )
                    else:
                        logger.error(f"Trial {trial_id} failed: {result.error_message}")

                    # MME (MOD-137): the rule trial is judged (in _report_*): propose the next
                    if result.trial_number == getattr(self, "rule_trial", None):
                        self.rule_trial = None

                    if result.trial_number in self.trial_objects:
                        del self.trial_objects[result.trial_number]

                    # Only count optimization trials toward completion
                    optimization_completed_count += 1

                elif result.trial_type == "baseline":
                    baseline_result = (
                        result.objective_values if result.success else "failed"
                    )
                    logger.info(
                        f"Baseline trial {trial_id} completed: {baseline_result}"
                    )
                    # Baseline trials don't count toward optimization progress

            except Exception as e:
                logger.error(f"Failed to report trial {trial_id} to Optuna: {e}")

        return optimization_completed_count

    # --- MME (MOD-139): live progress --------------------------------------------------------

    def _write_progress(self, phase: str | None = None, reruns: tuple[int, int] | None = None) -> None:
        """Rewrite the progress file (reporting/progress.py), when one was asked for. Never
        fails the study: a progress problem is logged and ignored."""
        path = progress.path_from_env()
        if path is None:
            return
        try:
            current = [progress.current_trial(t) for t in self.trial_objects.values()]
            if phase is None:
                if any(c["kind"] == "starting point" for c in current):
                    phase = "starting points"
                elif getattr(self, "planner", None) is not None and not self.rule_phase_over:
                    phase = "rules"
                else:
                    phase = "search"
            from ..reporting.decision_trail import trail

            progress.write(path, {
                "phase": phase,
                "trials_done": self.completed_trials,
                "trials_total": getattr(self, "_progress_total", None),
                "reruns_done": reruns[0] if reruns else None,
                "reruns_total": reruns[1] if reruns else None,
                "current": current,
                "trail": [row.__dict__ for row in trail(self.study)],
                "trials": progress.finished_trials(self.study),
            })  # fmt: skip
        except Exception as e:  # noqa: BLE001
            logger.warning("Could not write the progress file %s: %s", path, e)

    # --- MME (MOD-137): rule phase -------------------------------------------------------

    def _start_rule_phase(self) -> None:
        """Build the planner when diagnosis is on (after the baselines: their spread is the
        noise judge() measures changes against)."""
        self.planner = None
        self.rule_trial = None
        self.rule_phase_over = True
        diagnosis = getattr(self.config, "diagnosis", None)
        if diagnosis is None or not diagnosis.enabled:
            return
        noise = noise_from_baselines(self.study)
        self.planner = Planner(
            diagnosis.loaded,
            self.config.parameters,
            facts=diagnosis.facts,
            noise=noise,
            maximize=self.study.directions[0] == optuna.study.StudyDirection.MAXIMIZE,
        )
        self.rule_phase_over = False
        logger.info(
            "Rule phase: up to %d rule trials (%d rules); noise from %s",
            diagnosis.max_rule_trials, len(diagnosis.loaded.rules),
            "the baseline repeats" if noise else "the 5% default (fewer than two baselines)",
        )

    def _rule_trials_used(self) -> int:
        return sum(1 for t in self.study.get_trials(deepcopy=False) if RULE in t.user_attrs)

    def _enqueue_rule_trial(self) -> bool:
        """Enqueue the next rule trial; False when there is nothing to submit right now
        (a starting point still running, or the rule phase just ended without a search)."""
        busy = bool(self.active_trials)
        if self._rule_trials_used() < self.config.diagnosis.max_rule_trials:
            proposal = self.planner.propose(self.study)
            if proposal is not None:
                self.study.enqueue_trial(proposal.params, user_attrs=proposal.user_attrs())
                logger.info(
                    "Rule %s from trial %d: %s (predicted gain %s)",
                    proposal.rule.id, proposal.parent_trial, proposal.change.describe(),
                    "unknown" if proposal.gain is None else f"{proposal.gain:.0%}",
                )
                return True
            if busy:
                return False  # no incumbent yet: starting points queued or running
        self._end_rule_phase()
        return self.config.diagnosis.then_search

    def _end_rule_phase(self) -> None:
        """Hand over to the sampler, with frozen settings fixed (or stop: then_search off)."""
        self.rule_phase_over = True
        frozen = self.study.user_attrs.get(FROZEN) or {}
        if self.config.diagnosis.then_search and frozen:
            self.study.sampler = optuna.samplers.PartialFixedSampler(frozen, self.study.sampler)
        logger.info(
            "Rule phase over after %d rule trials; %s%s",
            self._rule_trials_used(),
            "the sampler takes over" if self.config.diagnosis.then_search else "stopping",
            f", with {frozen} fixed" if frozen and self.config.diagnosis.then_search else "",
        )

    def _stop_after_rules(self) -> bool:
        return (
            getattr(self, "planner", None) is not None
            and self.rule_phase_over
            and not self.config.diagnosis.then_search
        )

    def _judge_rule_trial(self, trial: optuna.Trial, values) -> None:
        """Judge a finished rule trial against its parent and store the verdict on it.

        Called just before the trial is told: Optuna doesn't change a finished trial's user
        attributes. The child is judged on a snapshot completed with its values.
        """
        if getattr(self, "planner", None) is None or RULE not in trial.user_attrs:
            return
        # A copy: in-memory storage hands out the stored trial itself.
        child = copy.deepcopy(self.study._storage.get_trial(trial._trial_id))
        child.state = TrialState.COMPLETE
        child.values = list(values) if values is not None else None
        parent = self.study.trials[trial.user_attrs[RULE_PARENT]]
        rule = self.planner.rulebook.get(trial.user_attrs[RULE])
        if rule is None:
            logger.warning("Trial %d: rule %r is no longer in the rulebook", trial.number, trial.user_attrs[RULE])
            return
        verdict = self.planner.judge(parent, child, rule)
        trial.set_user_attr(
            RULE_VERDICT,
            {"kept": verdict.kept, "reasons": verdict.reasons, "moved": {k: list(v) for k, v in verdict.moved.items()}},
        )
        logger.info(
            "Rule %s (%s) on trial %d: %s",
            rule.id, trial.user_attrs.get("rule_change"), trial.number,
            "kept" if verdict.kept else "reverted: " + "; ".join(verdict.reasons),
        )

    # --- MME (MOD-136): confirmation reruns ------------------------------------------------

    def _run_confirmation(self) -> None:
        """Rerun baseline, starting points and the best trial, interleaved (core/confirmation.py)."""
        from ..reporting.results_table import best_trial

        reruns = confirmation.plan(self.study, self.config, best_trial(self.study))
        if not reruns:
            logger.warning("Confirmation: nothing to rerun (no feasible baseline or trial)")
            return
        logger.info("Confirmation: %d reruns", len(reruns))
        startup_timeout = int(
            self.config.static_environment_variables.get("VLLM_STARTUP_TIMEOUT", 300)
        )
        for index, rerun in enumerate(reruns):
            trial = self.study.ask()
            trial.set_user_attr("confirmation_of", rerun.label)
            trial.set_user_attr("confirmation_source_trial", rerun.source_trial)
            trial.set_user_attr("confirmation_parameters", rerun.parameters)
            self.trial_objects[trial.number] = trial
            self._write_progress("confirmation", reruns=(index, len(reruns)))  # MME (MOD-139)
            trial_config = TrialConfig(
                study_name=self.config.study_name,
                trial_id=f"confirm_{index}_trial_{rerun.source_trial}",
                trial_number=trial.number,
                trial_type="confirmation",
                parameters=dict(rerun.parameters),
                parameter_configs=self.config.parameters,
                static_environment_variables=self.config.static_environment_variables,
                benchmark_config=self.config.benchmark,
                optimization_config=self.config.optimization,
                logging_config=self.config.logging_config,
                metrics_scraping_config=getattr(
                    self.config, "metrics_scraping", MetricsScrapingConfig()
                ),
                vllm_startup_timeout=startup_timeout,
            )
            logger.info(
                "Confirmation %d/%d: %s (trial %s)",
                index + 1, len(reruns), rerun.label, rerun.source_trial,
            )
            result = self._wait_for(
                self.backend.submit_trial(trial_config),
                timeout=startup_timeout + self.config.benchmark.max_seconds * 1.5 + 300,
            )
            if result is None:
                self._report_failure(trial.number, "confirmation rerun timed out")
                continue
            self._set_trial_user_attributes(trial.number, result)
            self._report_result(trial.number, result)
            self.trial_objects.pop(trial.number, None)

    def _wait_for(self, job_handle, timeout: float) -> TrialResult | None:
        """Poll one submitted trial until it finishes; None on timeout."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            completed, _ = self.backend.poll_trials([job_handle])
            if completed:
                return completed[0]
            time.sleep(POLL_RATE)
        return None

    # --- MME (MOD-136): result constraints and failures as infeasible trials -------------

    def _report_result(self, trial_number: int, result: TrialResult) -> bool:
        """Report a finished trial to Optuna with its constraints; True if it succeeded.

        A success is told with its objective values. A failure (or a success without
        objective values) is told COMPLETE with stand-in values and a violated
        ``trial_failed`` constraint, and keeps its reason in ``failure_reason``.
        """
        success = bool(result.success and result.objective_values)
        if not success:
            reason = result.error_message or "no objective values"
            self._report_failure(trial_number, reason, result.error_type)
            return False
        trial = self.trial_objects.get(trial_number)
        if trial is not None:
            values = constraint_values(
                self._result_constraints(), result.detailed_metrics, success=True
            )
            values.update(self._check_quality(trial, result))
            report_constraints(trial, values)
            self._judge_rule_trial(trial, result.objective_values)  # MME (MOD-137)
        else:
            logger.warning(
                "Trial %s not in cache; reporting without constraints", trial_number
            )
        self.study.tell(
            trial=trial_number,
            values=result.objective_values,
            state=TrialState.COMPLETE,
        )
        return True

    def _check_quality(self, trial: optuna.Trial, result: TrialResult) -> dict[str, float]:
        """Compare a successful trial's answers with the reference; its constraint value.

        The first baseline's answers become the reference; later baseline repeats measure
        the noise floor. Neither gets a quality constraint. Returns {} when the check is off
        or can't run (the reason is kept on the trial).
        """
        config = getattr(self.config, "quality", None)
        if config is None or not config.enabled:
            return {}
        answers = quality_check.load_answers(
            (result.detailed_metrics or {}).get("benchmark_results_file")
        )
        if not answers:
            trial.set_user_attr("quality_unchecked", "no answers in the benchmark results")
            return {}

        if result.trial_type == "baseline":
            if self._load_reference() is None:
                self._reference_answers = answers
                path = result.detailed_metrics["benchmark_results_file"]
                self.study.set_user_attr("quality_reference_file", path)
                trial.set_user_attr("quality_reference", True)
                return {}
            agreement = quality_check.compare(self._reference_answers, answers, getattr(config, "compare_tokens", None))  # MME (MOD-137)
            self._set_quality_attrs(trial, agreement)
            if agreement.token_agreement is not None and agreement.pairs >= config.min_pairs:
                floor = agreement.token_agreement
                self._noise_floor = floor if self._noise_floor is None else min(self._noise_floor, floor)
                self.study.set_user_attr("quality_noise_floor", self._noise_floor)
            return {}

        reference = self._load_reference()
        if reference is None:
            trial.set_user_attr("quality_unchecked", "no baseline answers to compare with")
            return {}
        agreement = quality_check.compare(reference, answers, getattr(config, "compare_tokens", None))  # MME (MOD-137)
        needed = quality_check.threshold(config, self._load_noise_floor())
        self._set_quality_attrs(trial, agreement)
        trial.set_user_attr("quality_threshold", round(needed, 4))
        parameters = {**(self.config.static_parameters or {}), **trial.params}
        if quality_check.unexpected_divergence(config, agreement, parameters):
            trial.set_user_attr("quality_unexpected_divergence", True)
            logger.warning(
                "Trial %s changed answers (token agreement %.3f) without an "
                "answer-changing setting; worth a look",
                trial.number,
                agreement.token_agreement,
            )
        return {
            quality_check.QUALITY_CONSTRAINT: quality_check.constraint_value(
                config, agreement, needed
            )
        }

    def _load_reference(self) -> dict[str, str] | None:
        """The reference answers, reloaded from the study after a resume."""
        if self._reference_answers is None:
            path = self.study.user_attrs.get("quality_reference_file")
            if path:
                self._reference_answers = quality_check.load_answers(path)
        return self._reference_answers

    def _load_noise_floor(self) -> float | None:
        if self._noise_floor is None:
            self._noise_floor = self.study.user_attrs.get("quality_noise_floor")
        return self._noise_floor

    @staticmethod
    def _set_quality_attrs(trial: optuna.Trial, agreement) -> None:
        trial.set_user_attr("quality_pairs", agreement.pairs)
        if agreement.exact_match is not None:
            trial.set_user_attr("quality_exact_match", round(agreement.exact_match, 4))
            trial.set_user_attr("quality_token_agreement", round(agreement.token_agreement, 4))

    def _result_constraints(self) -> list:
        return getattr(self.config.optimization, "result_constraints", None) or []

    def _report_failure(
        self, trial_number: int, reason: str, error_type: str | None = None
    ) -> None:
        """Tell a failed trial as infeasible, so the sampler steers away from it."""
        trial = self.trial_objects.get(trial_number)
        if trial is None:
            # Without the live trial we can't set constraints; fall back to upstream FAIL.
            self.study.tell(trial=trial_number, values=None, state=TrialState.FAIL)
            return
        trial.set_user_attr("failure_reason", reason[:2000])
        if error_type:
            trial.set_user_attr("error_type", error_type)
        report_constraints(
            trial,
            constraint_values(self._result_constraints(), None, success=False),
        )
        directions = [
            "maximize" if d == optuna.study.StudyDirection.MAXIMIZE else "minimize"
            for d in self.study.directions
        ]
        completed = [
            t.values
            for t in self.study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
            if "failure_reason" not in t.user_attrs
        ]
        stand_in = failure_stand_in_values(completed, directions)
        self._judge_rule_trial(trial, stand_in)  # MME (MOD-137)
        self.study.tell(
            trial=trial_number,
            values=stand_in,
            state=TrialState.COMPLETE,
        )

    def _is_duplicate_trial(self, params: dict[str, int | float | str | bool]) -> bool:
        """
        Check if the given parameters match any previously failed trial.

        This prevents the sampler from suggesting the exact same parameter
        combination that has already failed, which can happen despite using
        RetryFailedTrialCallback. The callback only prevents retry of the
        exact same trial object, but samplers can still suggest identical
        parameter combinations as "new" trials.

        Args:
            params: Parameter dictionary from trial.params

        Returns:
            True if these parameters match a failed trial, False otherwise
        """
        # Get failed trials (with caching for better performance)
        # Exclude baseline trials from duplicate check
        failed_trials = [
            trial
            for trial in self.study.trials
            if (
                trial.state in (TrialState.FAIL, TrialState.PRUNED)
                or "failure_reason" in trial.user_attrs  # MME: failures are COMPLETE
            )
            and not trial.user_attrs.get("is_baseline", False)
        ]

        for past_trial in failed_trials:
            # Compare parameter dictionaries
            # Both dicts should have the same keys and values
            if past_trial.params == params:
                logger.debug(
                    "Found duplicate parameters in failed trial %s: %s",
                    past_trial.number,
                    params,
                )
                return True

        return False

    def _check_constraints(
        self, parameters: dict[str, int | float | str | bool]
    ) -> bool:
        """
        Check if any constraints are violated.

        Args:
            parameters: Dictionary of parameter names to values

        Returns:
            True if any constraint is violated (evaluates to > 0), False otherwise
        """
        for constraint in self.config.constraints:
            try:
                result = constraint.evaluate_constraint(parameters)
                if result > 0:
                    logger.debug(
                        "Constraint violated: %s = %s > 0",
                        constraint.expression,
                        result,
                    )
                    return True
            except Exception as err:
                logger.warning(
                    "Failed to evaluate constraint '%s': %s. Treating as violated.",
                    constraint.expression,
                    err,
                )
                return True

        return False

    def _build_trial_config(self, trial: optuna.Trial) -> TrialConfig:
        """Build trial configuration from Optuna trial."""
        # Start with static parameters that apply to all trials
        parameters = self.config.static_parameters.copy()

        # Add optimizable parameter values using configured parameter definitions
        for param_name, param_config in self.config.parameters.items():
            if param_config.enabled:
                value = param_config.generate_optuna_suggest(trial)
                parameters[param_name] = value

        spec = self.config.speculative_decoding
        if spec is not None and spec.enabled:
            spec_json = spec.suggest(trial)
            if spec_json is not None:
                parameters["speculative_config"] = spec_json

        return TrialConfig(
            study_name=self.config.study_name,
            trial_id=f"trial_{trial.number}",
            trial_number=trial.number,
            trial_type="optimization",
            parameters=parameters,
            parameter_configs=self.config.parameters,
            static_environment_variables=self.config.static_environment_variables,
            benchmark_config=self.config.benchmark,
            optimization_config=self.config.optimization,
            logging_config=self.config.logging_config,
            metrics_scraping_config=getattr(
                self.config, "metrics_scraping", MetricsScrapingConfig()
            ),
        )

    def _set_trial_user_attributes(self, trial_number: int, result: TrialResult):
        """
        Store timing and error information as trial user attributes in Optuna database.

        Stores timing metrics, error_type, and error_message in trial_user_attributes
        table for post-study analysis.

        Why we cache trial objects:
        - trial objects from study.ask() allow calling set_user_attr() before tell()
        - self.study.trials[trial_number] doesn't exist until AFTER tell() is called
        - Uses public API (trial.set_user_attr) to avoid Optuna internal dependencies
        """
        trial = self.trial_objects.get(trial_number, None)
        if trial is None:
            logger.warning(
                f"Trial {trial_number} not in cache, cannot store user attributes"
            )
            return

        # Store timing information for ALL trials (success and failure)
        if result.execution_info:
            exec_info = result.execution_info
            from datetime import datetime

            # Set timestamp attributes (ISO format for better readability)
            if exec_info.start_time:
                trial.set_user_attr(
                    "trial_start_time",
                    datetime.fromtimestamp(exec_info.start_time).isoformat(),
                )

            if exec_info.end_time:
                trial.set_user_attr(
                    "trial_end_time",
                    datetime.fromtimestamp(exec_info.end_time).isoformat(),
                )

            # Set duration attributes (in seconds)
            if exec_info.vllm_startup_duration is not None:
                trial.set_user_attr(
                    "vllm_startup_duration_seconds",
                    round(exec_info.vllm_startup_duration, 2),
                )

            if exec_info.benchmark_duration is not None:
                trial.set_user_attr(
                    "benchmark_duration_seconds",
                    round(exec_info.benchmark_duration, 2),
                )

            if exec_info.duration_seconds is not None:
                trial.set_user_attr(
                    "total_duration_seconds",
                    round(exec_info.duration_seconds, 2),
                )

            # Set status attributes
            if exec_info.trial_status:
                trial.set_user_attr("trial_status", exec_info.trial_status)

            if exec_info.worker_node_id:
                trial.set_user_attr("worker_node_id", exec_info.worker_node_id)

        # Store error information for failed trials
        if not result.success:
            if result.error_type:
                trial.set_user_attr("error_type", result.error_type)
            if result.error_message:
                trial.set_user_attr("error_message", result.error_message)
            logger.info(
                f"Stored error attributes for trial {trial_number}: {result.error_type}"
            )

        self._set_log_metric_user_attrs(trial, result)
        self._store_trial_metrics(trial, result)  # MME

        # Log timing attributes stored
        if result.execution_info:
            logger.debug(
                f"Stored timing attributes for trial {trial_number}: "
                f"vllm_startup={result.execution_info.vllm_startup_duration}s, "
                f"benchmark={result.execution_info.benchmark_duration}s, "
                f"total={result.execution_info.duration_seconds}s, "
                f"status={result.execution_info.trial_status}"
            )

    @staticmethod
    def _store_trial_metrics(trial: optuna.Trial, result: TrialResult) -> None:
        """Keep a successful trial's numeric metrics on it (MME, MOD-136).

        The results table (reporting/results_table.py) is built from the study alone, so it
        works after a resume and needs no other files. GPU capture's machine readings and
        findings are kept alongside.
        """
        metrics = result.detailed_metrics or {}
        if not result.success or not metrics:
            return
        numbers = {
            key: float(value)
            for key, value in metrics.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        trial.set_user_attr("metrics", numbers)
        for key in ("machine_readings", "gpu_findings", "gpu_capture_error"):
            if metrics.get(key):
                trial.set_user_attr(key, metrics[key])

    def _set_log_metric_user_attrs(
        self, trial: optuna.Trial, result: TrialResult
    ) -> None:
        """
        Copy selected benchmark scalars onto the Optuna trial as user attributes
        for dashboard visibility (not objectives; not passed to study.tell).
        Applies to optimization trials and baseline reference trials alike.
        """
        if result.trial_type not in ("optimization", "baseline"):
            return
        names = self.config.optimization.log_metrics
        if not names or not result.success or not result.detailed_metrics:
            return
        for name in names:
            if name not in result.detailed_metrics:
                logger.warning(
                    "log_metrics: metric %r not found in detailed_metrics for trial %s; "
                    "skipping user attr",
                    name,
                    result.trial_number,
                )
                continue
            raw = result.detailed_metrics[name]
            try:
                value = float(raw)
            except (TypeError, ValueError):
                logger.warning(
                    "log_metrics: cannot coerce metric %r value %r to float for "
                    "trial %s; skipping user attr",
                    name,
                    raw,
                    result.trial_number,
                )
                continue
            trial.set_user_attr(f"metric_{name}", value)

    def get_best_baseline_result(self) -> list[float] | None:
        """Get the best baseline result for comparison."""
        if not self.baseline_results:
            return None

        if not self.config.optimization.objectives:
            return None

        # For single objective, find the best baseline based on optimization direction
        if len(self.config.optimization.objectives) == 1:
            objective = self.config.optimization.objectives[0]
            if objective.direction == "maximize":
                best_concurrency = max(
                    self.baseline_results.keys(),
                    key=lambda k: self.baseline_results[k][0],
                )
            else:  # minimize
                best_concurrency = min(
                    self.baseline_results.keys(),
                    key=lambda k: self.baseline_results[k][0],
                )
            return self.baseline_results[best_concurrency]
        else:
            # For multi-objective, return the first baseline
            # could be improved with Pareto analysis
            first_concurrency = min(self.baseline_results.keys())
            return self.baseline_results[first_concurrency]

    def get_optimization_results(
        self,
    ) -> dict[
        str,
        int
        | float
        | str
        | list[float]
        | list[dict[str, int | float | str | list[float] | None]]
        | dict[str, str | int | float]
        | None,
    ]:
        """Get optimization results summary."""
        # Get baseline results for comparison
        baseline_result = self.get_best_baseline_result()

        if self.config.optimization.is_multi_objective:
            # Multi-objective results
            pareto_front = []
            for t in self.study.best_trials[:10]:  # Top 10
                trial_data = {"trial": t.number, "values": t.values, "params": t.params}

                # Add baseline comparison for each objective
                if baseline_result and self.config.optimization.objectives:
                    improvements = []
                    for i, (value, objective) in enumerate(
                        zip(t.values, self.config.optimization.objectives)
                    ):
                        baseline_val = (
                            baseline_result[i] if i < len(baseline_result) else None
                        )
                        if baseline_val and baseline_val != 0:
                            if objective.direction == "maximize":
                                improvement = (
                                    (value - baseline_val) / baseline_val
                                ) * 100
                            else:  # minimize
                                improvement = (
                                    (baseline_val - value) / baseline_val
                                ) * 100
                            improvements.append(improvement)
                        else:
                            improvements.append(None)
                    trial_data["baseline_improvements"] = improvements

                pareto_front.append(trial_data)

            return {
                "type": "multi_objective",
                "approach": self.config.optimization.approach,
                "objectives": [
                    {
                        "metric": obj.metric,
                        "direction": obj.direction,
                    }
                    for obj in (self.config.optimization.objectives or [])
                ],
                "n_trials": len(self.study.trials),
                "n_pareto_solutions": len(self.study.best_trials),
                "pareto_front": pareto_front,
                "baseline_values": baseline_result,
            }
        else:
            # Single objective results
            best_trial = self.study.best_trial
            if not self.config.optimization.objectives:
                raise ValueError("No objectives defined")
            objective = self.config.optimization.objectives[0]

            # Calculate baseline improvement
            baseline_improvement = None
            if baseline_result and len(baseline_result) > 0 and baseline_result[0] != 0:
                baseline_val = baseline_result[0]
                if objective.direction == "maximize":
                    baseline_improvement = (
                        (best_trial.value - baseline_val) / baseline_val
                    ) * 100
                else:  # minimize
                    baseline_improvement = (
                        (baseline_val - best_trial.value) / baseline_val
                    ) * 100

            return {
                "type": "single_objective",
                "approach": self.config.optimization.approach,
                "objective": {
                    "metric": objective.metric,
                    "direction": objective.direction,
                },
                "n_trials": len(self.study.trials),
                "best_value": best_trial.value,
                "best_params": best_trial.params,
                "best_trial_number": best_trial.number,
                "baseline_value": baseline_result[0] if baseline_result else None,
                "baseline_improvement": baseline_improvement,
            }

    def resume_study(self) -> StudyController:
        """Resume an existing study from the database."""
        logger.info(f"Resuming study: {self.config.study_name}")
        logger.info(
            f"🔍 Study Name: {self.config.study_name} (use this name for log viewing)"
        )
        log_database_url = None
        log_file_path = None

        if self.config.logging_config:
            log_database_url = self.config.logging_config.get("database_url")
            log_file_path = self.config.logging_config.get("file_path")

        if not log_database_url and not log_file_path and self.config.database_url:
            log_database_url = self.config.database_url
        elif (
            not log_database_url and not log_file_path and not self.config.database_url
        ):
            # No PostgreSQL available - use file logging
            log_file_path = f"./logs/{self.config.study_name}"

        # Display appropriate instructions using the unified logs command
        if log_file_path:
            logger.info(
                f"📋 View logs with: auto-tune-vllm logs "
                f"--study-name {self.config.study_name} "
                f"--log-path {log_file_path}"
            )
        elif log_database_url:
            logger.info(
                f"📋 View logs with: auto-tune-vllm logs "
                f"--study-name {self.config.study_name} "
                f"--database-url {log_database_url}"
            )
        else:
            logger.info(
                "📋 Console logging only - no database or file logging configured"
            )

        # Count existing trials
        n_existing = len(self.study.trials)
        logger.info(f"Found {n_existing} existing trials in study")

        return self

    def _run_baseline_trials(self):
        """Run baseline trials using pure vLLM defaults.

        Adds max-num-seqs when concurrency > 256.
        Baseline trials are now added to the Optuna study and appear in dashboard.
        """
        if not self.config.baseline or not self.config.baseline.enabled:
            logger.warning(
                "No baseline configuration found or disabled, skipping baseline trials"
            )
            return
        logger.info("🔄 Running baseline trials...")

        repeats = getattr(self.config.baseline, "repeats", 1) or 1
        runs = [
            (concurrency, repeat)
            for concurrency in self.config.baseline.concurrency_levels
            for repeat in range(repeats)
        ]
        # MME: on resume, skip baseline runs the study already completed (they also
        # hold the quality reference, which a rerun must not replace).
        done = {
            (t.user_attrs.get("baseline_concurrency"), t.user_attrs.get("baseline_repeat"))
            for t in self.study.get_trials(deepcopy=False)
            if t.state == optuna.trial.TrialState.COMPLETE and t.user_attrs.get("is_baseline")
        }
        if done:
            runs = [run for run in runs if run not in done]
            logger.info(f"Baseline runs already in the study: {len(done)}; to run: {len(runs)}")
        for concurrency, repeat in runs:
            logger.info(
                f"Running baseline trial with concurrency={concurrency}"
                + (f" (repeat {repeat + 1}/{repeats})" if repeats > 1 else "")
            )

            # Create baseline trial config with custom parameters from config and adds
            # max-num-seqs when needed. Start with static parameters that apply to all
            # trials
            baseline_parameters = self.config.static_parameters.copy()
            # Add baseline-specific parameters from config (if any)
            if self.config.baseline.parameters:
                baseline_parameters.update(self.config.baseline.parameters)
            # Add max-num-seqs parameter only if concurrency > 256
            if concurrency > 256:
                baseline_parameters["max_num_seqs"] = concurrency

            # Enqueue baseline trial in Optuna study with fixed parameters
            # This ensures it appears in the dashboard and visualizations
            try:
                self.study.enqueue_trial(baseline_parameters)
                logger.debug(
                    f"Enqueued baseline trial with parameters: {baseline_parameters}"
                )
            except Exception as e:
                logger.error(f"Failed to enqueue baseline trial: {e}")
                continue  # Skip to next concurrency level - prevents study corruption

            # IMPORTANT: Code below only runs if enqueue succeeded
            # Get the trial object from Optuna (it will have the enqueued parameters)
            trial = self.study.ask()

            # Mark this trial as a baseline with user attributes
            trial.set_user_attr("is_baseline", True)
            trial.set_user_attr("baseline_concurrency", concurrency)
            trial.set_user_attr("baseline_repeat", repeat)

            # Cache trial object for setting additional user attributes later
            self.trial_objects[trial.number] = trial

            # Create special baseline trial configuration
            baseline_trial_config = TrialConfig(
                study_name=self.config.study_name,
                trial_id=f"baseline_concurrency_{concurrency}"
                + (f"_repeat_{repeat}" if repeats > 1 else ""),
                trial_number=trial.number,  # Use Optuna trial number
                trial_type="baseline",
                parameters=baseline_parameters,
                parameter_configs=self.config.parameters,
                static_environment_variables=self.config.static_environment_variables,
                benchmark_config=self.config.benchmark,
                optimization_config=self.config.optimization,
                logging_config=self.config.logging_config,
                metrics_scraping_config=getattr(
                    self.config, "metrics_scraping", MetricsScrapingConfig()
                ),
                vllm_startup_timeout=int(
                    self.config.static_environment_variables.get(
                        "VLLM_STARTUP_TIMEOUT", 300
                    )
                ),
            )

            try:
                # Submit baseline trial to execution backend
                job_handle = self.backend.submit_trial(baseline_trial_config)

                # Wait for baseline trial to complete using polling mechanism
                logger.info(
                    f"⏳ Waiting for baseline trial #{trial.number} "
                    f"(concurrency={concurrency}) to complete..."
                )

                import time

                timeout_seconds = TWO_HOURS_IN_SECONDS
                start_time = time.time()
                poll_interval = POLL_RATE  # Poll every 5 seconds

                while time.time() - start_time < timeout_seconds:
                    # Poll for completion
                    completed_results, _ = self.backend.poll_trials([job_handle])

                    if completed_results:
                        # Trial completed
                        trial_result = completed_results[0]
                        logger.info(
                            f"✅ Baseline trial #{trial.number} "
                            f"(concurrency={concurrency}) completed:"
                        )

                        # Set timing and error user attributes
                        self._set_trial_user_attributes(trial.number, trial_result)

                        if trial_result.success and trial_result.objective_values:
                            logger.info(
                                f"   Objectives: {trial_result.objective_values}"
                            )
                            # Store baseline results for comparison (the first
                            # successful repeat; repeats only measure noise)
                            self.baseline_results.setdefault(
                                concurrency, trial_result.objective_values
                            )
                            # Report to Optuna so it appears in dashboard
                            self._report_result(trial.number, trial_result)
                            # Count baseline trial as completed
                            self.completed_trials += 1
                        else:
                            logger.error(
                                f"❌ Baseline trial failed: "
                                f"{trial_result.error_message}"
                            )
                            # Report failure to Optuna (infeasible, with the reason)
                            self._report_result(trial.number, trial_result)
                            # Count baseline trial as completed (even if failed)
                            self.completed_trials += 1

                        # Clean up trial object cache
                        if trial.number in self.trial_objects:
                            del self.trial_objects[trial.number]

                        break
                    else:
                        # Still running, wait and poll again
                        time.sleep(poll_interval)
                else:
                    # Timeout reached
                    logger.error(
                        f"❌ Baseline trial #{trial.number} "
                        f"(concurrency={concurrency}) "
                        f"timed out after {timeout_seconds} seconds"
                    )
                    # Report timeout as failure to Optuna
                    self._report_failure(
                        trial.number, f"timed out after {timeout_seconds} seconds"
                    )
                    # Count baseline trial as completed (even if timed out)
                    self.completed_trials += 1
                    # Clean up trial object cache
                    if trial.number in self.trial_objects:
                        del self.trial_objects[trial.number]

            except Exception as e:
                logger.error(
                    f"❌ Baseline trial #{trial.number} "
                    f"(concurrency={concurrency}) failed: {e}"
                )
                # Report exception as failure to Optuna
                self._report_failure(trial.number, str(e))
                # Count baseline trial as completed (even if excepted)
                self.completed_trials += 1
                # Clean up trial object cache
                if trial.number in self.trial_objects:
                    del self.trial_objects[trial.number]
                # Continue with other concurrency levels
                continue

        logger.info("✅ Baseline trials completed")
