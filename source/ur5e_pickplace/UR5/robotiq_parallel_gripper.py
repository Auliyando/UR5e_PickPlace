from typing import Callable, Dict, List, Optional, Tuple, Union
import omni.kit.app
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot.manipulators.grippers.gripper import Gripper
from isaacsim.core.utils.prims import get_prim_at_path
from isaacsim.core.utils.stage import get_stage_units
from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, PhysicsSchemaTools, Gf, Sdf
import numpy as np
import omni
import math


class MimicGripper(Gripper):
    """
    A specialized implementation of the Gripper class for grippers with mimic joints.
    Only one joint is actively controlled, and the other joints mimic its motion.

    Args:
        end_effector_prim_path (str): Prim path of the gripper's end effector.
        joint_opened_position (float): Position of the active joint when the gripper is fully opened.
        joint_closed_position (float): Position of the active joint when the gripper is fully closed.
        joint_dof_index (Optional[int]): Index of the actively controlled joint.
        action_delta (Optional[float]): Incremental delta for joint movement.
    """

    def __init__(
        self,
        end_effector_prim_path: str,
        joint_opened_position: float = 0.0,
        joint_closed_position: float = 45.0,
        joint_dof_index: Optional[int] = 8,
        action_delta: Optional[float] = 5.0,
    ) -> None:
        super().__init__(end_effector_prim_path=end_effector_prim_path)
        self._joint_opened_position = joint_opened_position
        self._joint_closed_position = joint_closed_position
        self._joint_dof_index = joint_dof_index
        self._action_delta = action_delta
        self._last_target_position = None

    def open(self) -> None:
        """
        Applies actions to the articulation that opens the gripper (e.g., to release an object held).
        """
        try:
            self._articulation_apply_action_func(self.forward(action="open"))
        except AttributeError as e:
            raise RuntimeError("Failed to open gripper: Missing required articulation function.") from e
        except Exception as e:
            raise RuntimeError(f"Unexpected error while opening gripper: {e}") from e

    def close(self) -> None:
        """
        Applies actions to the articulation that closes the gripper (e.g., to hold an object).
        """
        try:
            self._articulation_apply_action_func(self.forward(action="close"))
        except AttributeError as e:
            raise RuntimeError("Failed to close gripper: Missing required articulation function.") from e
        except Exception as e:
            raise RuntimeError(f"Unexpected error while closing gripper: {e}") from e

    @property
    def joint_opened_positions(self) -> int:
        """
        Returns:
            int: Joint position of the active joint when opened.
        """
        return int(self._joint_opened_position)

    @property
    def joint_closed_positions(self) -> int:
        """
        Returns:
            int: Joint position of the active joint when closed.
        """
        return int(self._joint_closed_position)

    def set_action_delta(self, value: float) -> None:
        """
        Sets the delta to apply for the joint position when opening or closing the gripper.

        Args:
            value (float): Delta value.
        """
        if value <= 0:
            raise ValueError("Action delta must be a positive value.")
        self._action_delta = value

    def get_action_delta(self) -> float:
        """
        Returns:
            float: Delta that will be applied for the joint position when opening or closing the gripper.
        """
        return self._action_delta

    def initialize(
        self,
        articulation_apply_action_func: Callable,
        get_joint_positions_func: Callable,
        set_joint_positions_func: Callable,
        dof_names: List,
        physics_sim_view: Optional[object] = None,
    ) -> None:
        """
        Initialize the gripper with a specific DOF index and joint name.

        Args:
            articulation_apply_action_func (Callable): Function to apply articulation actions.
            get_joint_positions_func (Callable): Function to get joint positions.
            set_joint_positions_func (Callable): Function to set joint positions.
            dof_names (List): List of DOF names.
            physics_sim_view (Optional[object]): Current physics simulation view.

        Raises:
            Exception: If the specified DOF name or index is not found.
        """
        super().initialize(physics_sim_view=physics_sim_view)
        self._get_joint_positions_func = get_joint_positions_func
        self._set_joint_positions_func = set_joint_positions_func
        self._articulation_apply_action_func = articulation_apply_action_func

        # Validate DOF index and name
        if self._joint_dof_index >= len(dof_names):
            raise IndexError(f"DOF index {self._joint_dof_index} is out of range.")
        if dof_names[self._joint_dof_index] != "robotiq_85_left_knuckle_joint":
            raise ValueError(f"DOF name mismatch at index {self._joint_dof_index}.")

        # Get the current joint position for the specified DOF
        current_joint_positions = get_joint_positions_func()
        if not hasattr(self, "_default_state") or self._default_state is None:
            self._default_state = np.array([current_joint_positions[self._joint_dof_index]])

    def post_reset(self) -> None:
        """
        Resets the gripper to its default state.
        """
        try:
            super().post_reset()
            self._set_joint_positions_func(
                positions=self._default_state, joint_indices=[self._joint_dof_index]
            )
        except Exception as e:
            raise RuntimeError(f"Failed to reset gripper: {e}") from e

    def set_joint_position(self, position: float) -> None:
        """
        Sets the joint position of the active joint.

        Args:
            position (float): Joint position of the active joint.

        Raises:
            ValueError: If the position is out of range.
        """
        if not (self._joint_opened_position <= position <= self._joint_closed_position):
            raise ValueError(f"Position {position} is out of range.")
        try:
            self._set_joint_positions_func(
                positions=[position], joint_indices=[self._joint_dof_index]
            )
        except Exception as e:
            raise RuntimeError(f"Failed to set joint position: {e}") from e

    def get_joint_position(self) -> float:
        """
        Gets the current joint position of the active joint, clamped to the interval [0, 0.8].

        Returns:
            float: Clamped joint position of the active joint.
        """
        try:
            position = self._get_joint_positions_func(joint_indices=[self._joint_dof_index])[0]
            clamped_position = max(0.0, min(0.8, position))
            return 0.0 if math.isclose(clamped_position, 0.0, abs_tol=1e-6) else clamped_position
        except Exception as e:
            raise RuntimeError(f"Failed to get joint position: {e}") from e

    def forward(self, action: str) -> ArticulationAction:
        """
        Calculates the ArticulationAction for the articulation joint corresponding to "open" or "close" actions.

        Args:
            action (str): "open" or "close" as an abstract action.

        Raises:
            Exception: If the action is not defined.

        Returns:
            ArticulationAction: Articulation action to be passed to the articulation.
        """
        # Get the current joint position
        current_joint_position = self.get_joint_position()

        # Determine the target position based on the action
        if action == "close":
            # Incrementally close the gripper
            target_position = min(current_joint_position + 45.0, 45.0)  # Ensure it doesn't exceed 45
        elif action == "open":
            # Incrementally open the gripper
            target_position = max(current_joint_position - 45.0, 0.0)  # Ensure it doesn't go below 0
        else:
            raise Exception(f"Action '{action}' is not defined for MimicGripper.")

        # Debugging output for target position
        print(f"Action: {action}, Current Position: {current_joint_position}, Target Position: {target_position}")

        # Create and return the articulation action
        return ArticulationAction(joint_positions=[target_position])

    def apply_action(self, control_actions: ArticulationAction) -> None:
        """
        Applies actions to the joint of the gripper.

        Args:
            control_actions (ArticulationAction): ArticulationAction for the active joint.

        Raises:
            RuntimeError: If the DriveAPI is not found or fails.
        """
        try:
            target_position = control_actions.joint_positions[0]
            robotiq_prim = get_prim_at_path("/World/ur5e_robotiq_2f_85/robotiq_joints/robotiq_85_left_knuckle_joint")
            robotiq_drive = UsdPhysics.DriveAPI.Get(robotiq_prim, "angular")

            if robotiq_drive:
                robotiq_drive.GetTargetPositionAttr().Set(float(target_position))
            else:
                raise RuntimeError("DriveAPI not found for the specified joint.")
        except Exception as e:
            raise RuntimeError(f"Failed to apply action: {e}") from e