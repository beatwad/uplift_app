import os
import subprocess

from typing import List


class Flow:
    """
    Simple stage-based flow manager for multi-step processes.

    Each stage is identified by a string ID. Completion of a stage is
    persisted via a flag file in the run directory, which allows flows
    to be resumed from the last successfully completed stage.

    Parameters
    ----------
    run_id : str
        Identifier of the current run; used as a directory name.
    runs_root_path : str
        Root directory that will contain the per-run directory.
    stages : list of str, optional
        Ordered list of stage identifiers. Can be set later via
        `set_stages`.
    """

    def __init__(
        self,
        run_id: str,
        runs_root_path: str,
        stages: List[str] = None,
    ):
        """
        Initialize a new `Flow` instance.

        This creates (if necessary) a run-specific directory under
        `runs_root_path` and optionally registers the list of stages.

        Parameters
        ----------
        run_id : str
            Identifier of the current run.
        runs_root_path : str
            Root directory for all runs.
        stages : list of str, optional
            Ordered list of stage identifiers.
        """
        self.run_id = run_id
        self.directory = os.path.join(runs_root_path, run_id)
        if not os.path.exists(self.directory):
            os.mkdir(self.directory)
        if stages is not None:
            self.set_stages(stages)

    def set_stages(self, stages: List[str]):
        """
        Register the list of stages for the flow.

        Parameters
        ----------
        stages : list of str
            Ordered list of stage identifiers.
        """
        self.stages = stages

    def get_directory(self):
        """
        Return the directory associated with the current run.

        Returns
        -------
        str
            Absolute path to the run directory.
        """
        return self.directory

    def commit_stage(self, stage_id: str):
        """
        Mark a stage as successfully completed.

        This is implemented by creating a flag file named
        ``_stage_{stage_id}_completed.flg`` in the run directory.

        Parameters
        ----------
        stage_id : str
            Identifier of the stage to commit.
        """
        subprocess.run(
            f'touch "{self.get_directory()}/_stage_{stage_id}_completed.flg"', shell=True
        )

    def detect_last_successfull_stage(self) -> str:
        """
        Detect the last successfully completed stage.

        Stages are checked in the order of ``self.stages``. The last
        stage for which a completion flag exists is returned.

        Returns
        -------
        str or None
            Identifier of the last completed stage, or ``None`` if
            no stages have been completed yet.
        """
        result = None
        for stage_id in self.stages:
            result = (
                stage_id
                if os.path.exists(f"{self.get_directory()}/_stage_{stage_id}_completed.flg")
                else result
            )
        return result

    def restore_stage(self, stage_id: str):
        """
        Restore state for a given stage.

        This calls a bound method named ``_restore_stage_{stage_id}``.
        Such methods must be implemented in subclasses or in mixins.

        Parameters
        ----------
        stage_id : str
            Identifier of the stage to restore.
        """
        self.__getattribute__(f"_restore_stage_{stage_id}")()

    def get_stage_num(self, stage_id: str) -> int:
        """
        Get the index of a stage in the configured stage list.

        Parameters
        ----------
        stage_id : str or None
            Identifier of the stage.

        Returns
        -------
        int
            Zero-based index of the stage in ``self.stages``.
            Returns ``-1`` if ``stage_id`` is ``None``.
        """
        return -1 if stage_id is None else self.stages.index(stage_id)

    def get_previous_stage(self, stage_id: str) -> int:
        """
        Get the identifier of the stage that precedes the given one.

        Parameters
        ----------
        stage_id : str or None
            Identifier of the reference stage.

        Returns
        -------
        str or None
            Identifier of the previous stage, or ``None`` if the
            reference stage is the first one or does not exist.
        """
        stage_num = self.get_stage_num(stage_id)
        return None if stage_num <= 0 else self.stages[stage_num - 1]

    def run_stage(self, stage_id: str):
        """
        Execute a single stage and mark it as completed.

        The implementation calls a bound method named
        ``_run_stage_{stage_id}`` and then writes the completion flag.
        Stage-specific logic must be implemented by subclasses.

        Parameters
        ----------
        stage_id : str
            Identifier of the stage to run.
        """
        self.__getattribute__(f"_run_stage_{stage_id}")()
        self.commit_stage(stage_id)

    def run(self):
        """
        Run the flow from the last completed stage onward.

        If at least one stage has been completed, the corresponding
        restore method is invoked first. All subsequent stages (those
        whose completion flags are missing) are then executed in order.
        """
        last_successfull_stage = self.detect_last_successfull_stage()
        if last_successfull_stage is not None:
            self.restore_stage(last_successfull_stage)

        last_successfull_stage_num = self.get_stage_num(last_successfull_stage)
        for stage_id in self.stages[last_successfull_stage_num + 1 :]:
            self.run_stage(stage_id)
