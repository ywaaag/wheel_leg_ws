"""Versioned posture-quality failure; explicit tensors, no environment/IO/RNG."""
import torch

from native_stand.tasks.motion.quality_termination import (
    CAUSES as CAUSES,
)
from native_stand.tasks.motion.quality_termination import (
    VERSION as VERSION,
)
from native_stand.tasks.motion.quality_termination import (
    QualityTermination as QualityTermination,
)
from native_stand.tasks.motion.quality_termination import (
    configuration as configuration,
)

def huber(x):
 a=x.abs();return torch.where(a<=1,.5*x.square(),a-.5)

def apply_reward(base,*,posture,wheel_offset,leg_q,controlled,valid,quality_failed,physical_failed,fault,config,reward_config=None):
 """Keep failed samples, suppress ongoing positive payoff, emit one unscaled event."""
 if config!=configuration():raise ValueError('quality reward declaration differs')
 raw=base['raw'].clone();weights=raw.new_tensor(reward_config['weights'] if reward_config else [.5,4,2,1,2,2,-1,-.5,-.5,-.2,-.3,-.15,-.02,-.002])
 mirror=torch.stack((leg_q[:,0]+leg_q[:,2],leg_q[:,1]-leg_q[:,3]),-1)
 raw[:,9]=huber(mirror/.10).mean(-1)
 raw[:,10]=huber(torch.relu(wheel_offset.abs()-.01)/.03)
 raw[:,11]=huber((posture[:,2]-posture[:,3])/.02)
 failed=(quality_failed|physical_failed)&controlled&valid&~fault
 eligible=controlled&valid&~quality_failed&~physical_failed&~fault
 raw=torch.where(eligible[:,None],raw,torch.zeros_like(raw))
 tails=torch.stack((huber(torch.relu(posture[:,0].abs()-.10)/.20),huber(torch.relu(posture[:,1].abs()-.05)/.10)),-1)
 tails=torch.where(eligible[:,None],tails,torch.zeros_like(tails))
 raw=torch.cat((raw,tails),-1);weights=torch.cat((weights,raw.new_tensor(reward_config['posture_tail']['weights'] if reward_config else [-.5,-.5])))
 density=raw*weights;dt=density*.01;events=raw.new_zeros(len(raw),3);events[:,1]=failed*config['failure_event_reward']
 return {**base,'fields':(*base['fields'],'pitch_excess','roll_excess'),'raw':raw,'density':density,'dt':dt,'events':events,
  'total':dt.sum(-1)+events.sum(-1),'eligible':eligible,'failure_event_mask':failed}

def score_quality(result,state,posture,geometry,controlled):
 from native_stand.recovery.standing import longitudinal_geometry
 mask=controlled.bool()&state[:,29].bool();s=state[mask];p=posture[mask];g=geometry[mask]
 checks=result['checks'];complete=len(s)>=3000
 checks['quality_complete_window']=complete
 if complete:
  p=p[1000:1800];g=g[1000:1800]
  offset=longitudinal_geometry(g[:,:6].reshape(-1,2,3),g[:,6:9]).abs()
  checks.update(roll_quality=float(p[:,1].abs().mean())<=.10 and float(torch.quantile(p[:,1].abs(),.95))<=.20,
   leg_balance_quality=float((p[:,2]-p[:,3]).abs().mean())<=.02,
   wheel_alignment_quality=float(offset.mean())<=.04,
   joint_mirror_quality=float(p[:,4:6].abs().mean(0).max())<=.10)
 result.update(accepted=all(checks.values()),failed_checks=[k for k,v in checks.items() if not v],quality_termination_version=VERSION)
 return result
