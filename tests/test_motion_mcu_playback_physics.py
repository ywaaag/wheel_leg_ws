"""Historical local-asset MuJoCo integration checks; requires explicit physics authorization.

Kept outside PORTABLE: these tests intentionally call mj_step. No assertions removed.
"""
FROZEN_TEST_SCOPE = "PHYSICS"
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
MCU_SPEC = ROOT / "configs/experiments/2026_10_25-17_15__motion500_mcu312_interface_resume/spec.json"
LEGACY_SPEC = ROOT / "configs/experiments/2026_10_23-15_16__motion_fixed_height184_9953/spec.json"

def test_loop_starts_the_legacy_chain_at_034_with_a_closed_chain():
 mujoco=pytest.importorskip('mujoco')
 import time
 from validate_native_mujoco import binding
 from validate_motion31_mujoco import actuator_cfg,case
 from compare_motion_timing_profiles import apply_actuator_profile
 xml=Path('/home/kellen/wheel_leg_sim2sim/assets/wheeled_infantry.xml')
 if not (LEGACY_SPEC.exists() and xml.exists()):pytest.skip('legacy playback fixture absent')
 spec=json.loads(LEGACY_SPEC.read_text())
 cfg=actuator_cfg(SimpleNamespace(leg_armature_m=.35,mcu_execution=False),spec)
 model=mujoco.MjModel.from_xml_path(str(xml));refs=binding(model)
 original={k:getattr(model,k).copy() for k in ('dof_armature','dof_damping','dof_frictionloss')}
 apply_actuator_profile(model,refs,cfg,original)
 class ZeroActor:
  def mean(self,obs,name=None):return torch.zeros(1,6)
  def names(self):return ['zero']
 summary,arrays=case(spec,model,refs,ZeroActor(),[0.,0.],time.monotonic()+1.2,cfg=cfg)
 assert summary['controlled_samples']>0
 height=arrays['state'][:,3]
 assert abs(height[0]-.34)<2e-3,height[0]
 assert arrays['state'][0,7]<5e-3  # closed chain still holds on the first recorded step


def test_loop_runs_1ms_execution_with_the_declared_initial_pose():
 mujoco=pytest.importorskip('mujoco')
 xml=Path('/home/kellen/wheel_leg_sim2sim/assets/wheeled_infantry.xml')
 if not (MCU_SPEC.exists() and xml.exists()):pytest.skip('MCU playback fixture absent')
 import time
 from validate_native_mujoco import binding
 from validate_motion31_mujoco import actuator_cfg,case
 from compare_motion_timing_profiles import apply_actuator_profile
 import sys
 sys.path.insert(0,str(ROOT/'scripts'))
 spec=json.loads(MCU_SPEC.read_text())
 cfg=actuator_cfg(SimpleNamespace(leg_armature_m=.012,zero_latency=False),spec)
 model=mujoco.MjModel.from_xml_path(str(xml));refs=binding(model)
 original={k:getattr(model,k).copy() for k in ('dof_armature','dof_damping','dof_frictionloss')}
 apply_actuator_profile(model,refs,cfg,original)
 class ZeroActor:
  def mean(self,obs,name=None):return torch.zeros(1,6)
  def names(self):return ['zero']
 summary,arrays=case(spec,model,refs,ZeroActor(),[0.,0.],time.monotonic()+1.5,cfg=cfg)
 assert summary['controlled_samples']>0
 assert arrays['mcu_motor_nm'].shape==(summary['controlled_samples'],6)
 assert arrays['mcu_driver_nm'].shape==(summary['controlled_samples'],6)
 assert np.isfinite(arrays['mcu_spring_nm']).all()
 assert np.allclose(arrays['applied_torque'],arrays['mcu_motor_nm']+arrays['mcu_spring_nm'],atol=1e-6)

