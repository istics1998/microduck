"""Replay every released network in its matching task, with canonical legacy layout mapping."""
import argparse,hashlib,json,os
from pathlib import Path
os.environ['MICRODUCK_PLASTIC_GEARS']='1'
os.environ.setdefault('MUJOCO_GL','egl')
import imageio.v2 as imageio
import numpy as np
import onnxruntime as ort
import torch
import mjlab_microduck.tasks
from mjlab_microduck import layout
from mjlab.tasks.registry import load_env_cfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
ROOT=Path(__file__).resolve().parents[1];POL=ROOT/'assets';OUT=ROOT/'outputs';OUT.mkdir(parents=True,exist_ok=True)
CASES={
 'walk':('alpha_walking.onnx','Mjlab-Velocity-Flat-MicroDuck',8),
 'getup':('alpha_stand.onnx','Mjlab-StandUp-Flat-MicroDuck',10),
 'velstand':('velstand.onnx','Mjlab-VelStand-Flat-Backlash-MicroDuck',12),
 'sitstand':('alpha_sitstand.onnx','Mjlab-SitStand-Flat-MicroDuck',10),
 'pick':('alpha_ground_pick.onnx','Mjlab-GroundPick-Flat-MicroDuck',8),
 'kick_left':('ball_kick_left.onnx','Mjlab-BallKickLeft-Flat-MicroDuck',7),
 'kick_right':('ball_kick_right.onnx','Mjlab-BallKick-Flat-MicroDuck',7),
 'roulade':('roulade.onnx','Mjlab-Roulade-Flat-MicroDuck',8),
 'roller':('roller.onnx','Mjlab-Velocity-Flat-MicroDuck-Rollers',8),
 'crouch':('roller_crouch.onnx','Mjlab-RollerCrouch-Flat-MicroDuck',10)}
ap=argparse.ArgumentParser();ap.add_argument('case',choices=CASES);ap.add_argument('--no-video',action='store_true');ap.add_argument('--seed',type=int,default=42);ap.add_argument('--output-root',type=Path);ap.add_argument('--policy',type=Path);ap.add_argument('--reset-policy-history',action='store_true');ap.add_argument('--behavior-duration',type=float);ap.add_argument('--trace',action='store_true');ap.add_argument('--settle-seconds',type=float,default=1.0);ap.add_argument('--deployment-no-push',action='store_true');ap.add_argument('--standby-policy',choices=['alpha_stand.onnx','velstand.onnx'],default='alpha_stand.onnx');ap.add_argument('--speed',type=float);args=ap.parse_args()
if args.output_root:OUT=args.output_root;OUT.mkdir(parents=True,exist_ok=True)
adapter=None
filename,task,seconds=CASES[args.case]
cfg=load_env_cfg(task,play=True);cfg.scene.num_envs=1;cfg.seed=args.seed;cfg.episode_length_s=1000
manifest={p['file']:p for p in json.loads((POL/'manifest.json').read_text())['policies']}
cfg.actions['joint_pos'].scale=float(manifest[filename].get('action_scale',1.0))
# The deployment runtime does not teleport when a maneuver tilts the body. Keep NaN/time guards;
# measure actual pose below, including failed landings, rather than hiding them with resets.
cfg.terminations={k:v for k,v in cfg.terminations.items() if k in ('time_out','nan_state')}
for k in ['head_pose','body_pose']:
 if k in cfg.commands:cfg.commands[k].ranges=tuple((0,0) for _ in cfg.commands[k].ranges)
if args.deployment_no_push:
 removed_events={k for k,v in cfg.events.items() if v.mode=='interval'}
 cfg.events={k:v for k,v in cfg.events.items() if k not in removed_events}
 cfg.curriculum={k:v for k,v in cfg.curriculum.items() if v.params.get('event_name') not in removed_events}
if args.case=='velstand':
 # Rehearse one recovery followed by walking, without recurring training kicks.
 cfg.events={k:v for k,v in cfg.events.items() if v.mode!='interval'}
if args.case=='getup':
 p=cfg.events['set_ground_state'].params
 p.update(face_down_prob=1.0,face_up_prob=0.0,sitting_prob=0.0,standing_prob=0.0)
if args.case=='roulade':
 # Deployment starts standing; reverse-curriculum spawns are training only.
 cfg.events['set_roulade_state'].params.update(standing_prob=1.0,midroll_prob=0.0)
if args.case=='sitstand':
 p=cfg.events['set_ground_state'].params;p.update(sitting_prob=0.0,standing_prob=1.0)
if hasattr(cfg.commands['twist'],'randomize_phase'):cfg.commands['twist'].randomize_phase=False
cfg.viewer.origin_type=cfg.viewer.OriginType.ASSET_ROOT;cfg.viewer.entity_name='robot';cfg.viewer.distance=0.9;cfg.viewer.elevation=-18;cfg.viewer.azimuth=135;cfg.viewer.width=640;cfg.viewer.height=360
ort_options=ort.SessionOptions();ort_options.intra_op_num_threads=ort_options.inter_op_num_threads=1
policy_path=args.policy.resolve() if args.policy else POL/filename
session=ort.InferenceSession(str(policy_path),sess_options=ort_options,providers=['CPUExecutionProvider'])
fallback=ort.InferenceSession(str(POL/args.standby_policy),sess_options=ort_options,providers=['CPUExecutionProvider']) if args.case.startswith('kick') or args.case=='roulade' else None
if args.case in ('pick','crouch'):fallback=ort.InferenceSession(str(POL/('roller.onnx' if args.case=='crouch' else 'alpha_stand.onnx')),sess_options=ort_options,providers=['CPUExecutionProvider'])
env=RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg,device='cuda:0',render_mode=None if args.no_video else 'rgb_array'));u=env.unwrapped;r=u.scene['robot'];term=u.command_manager.get_term('twist')
obs,_=env.reset()
if args.case=='roulade':
 event=u.event_manager.get_term_cfg('set_roulade_state');p=dict(event.params)
 p.update(standing_prob=1.0,midroll_prob=0.0)
 event.func(u,torch.tensor([0],device=u.device),**p)
 u.sim.forward();u.scene.update(0.0);obs=env.get_observations()
if args.case=='getup':
 from mjlab_microduck.tasks.mdp import set_random_ground_state
 p=dict(cfg.events['set_ground_state'].params);p.update(face_down_prob=1.0,face_up_prob=0.0,sitting_prob=0.0,standing_prob=0.0)
 set_random_ground_state(u,torch.tensor([0],device=u.device),**p);u.sim.forward();u.scene.update(0.0);obs=env.get_observations()
if args.case=='velstand':
 event=cfg.events['random_prone_init'];p=dict(event.params);p.update(prone_prob=1.0,face_down_prob=1.0,side_prob=0.0,crouch_prob=0.0)
 event.func(u,torch.tensor([0],device=u.device),**p);u.sim.forward();u.scene.update(0.0);obs=env.get_observations()
observer=None;speed_pi=None
initial_quat=r.data.root_link_quat_w[0].clone()
initial_tilt=float(torch.rad2deg(torch.acos((1-2*(initial_quat[1]**2+initial_quat[2]**2)).clamp(-1,1))))
start=r.data.root_link_pos_w[0].cpu().numpy().copy();ball0=u.scene['ball'].data.root_link_pos_w[0].cpu().numpy().copy() if 'ball' in u.scene.entities else None
trace_rows=[];rows=[];velocity_rows=[];mouth_heights=[];resets=0;target_ticks=0;video=OUT/(filename.removesuffix('.onnx')+'.mp4');writer=None if args.no_video else imageio.get_writer(video,fps=25,codec='libx264',macro_block_size=2)
try:
 with torch.no_grad():
  for i in range(round(seconds/u.step_dt)):
   t=i*u.step_dt
   start_s=2.0 if args.case=='crouch' else args.settle_seconds
   behavior_duration=args.behavior_duration if args.behavior_duration is not None else {'kick_left':.5,'kick_right':.5,'roulade':1.0,'pick':2.8,'crouch':3.5}.get(args.case,0)
   active=(start_s<=t<start_s+behavior_duration) if fallback else True
   if args.case.startswith('kick') and i==round(start_s/u.step_dt):
    event=cfg.events['reset_ball'];params=dict(event.params);params['noise_xy']=0.0;event.func(u,torch.tensor([0],device=u.device),**params);u.sim.forward();u.scene.update(0.0);ball0=u.scene['ball'].data.root_link_pos_w[0].cpu().numpy().copy()
   if args.case in ('pick','crouch') and active:
    phase=(t-start_s)/term._period;term._gp_phase[:]=phase;term.vel_command_b[:]=torch.tensor([np.cos(2*np.pi*phase),np.sin(2*np.pi*phase),0],device=u.device)
   if args.case in ('walk','velstand','roller'):
    term.vel_command_b[:]=torch.tensor([(args.speed if args.speed is not None else (0.5 if args.case in ('roller','velstand') else 0.2)) if t>=(4 if args.case=='velstand' else 2) else 0,0,0],device=u.device)
    for flag in ('is_standing_env','is_heading_env','is_world_env','is_forward_env','is_rotation_env'):
     if hasattr(term,flag):getattr(term,flag)[:]=False
   if args.case=='sitstand':term.vel_command_b[:]=torch.tensor([float(1<=t<5),0,0],device=u.device)
   elif args.case=='getup' or args.case.startswith('kick') or args.case=='roulade':term.vel_command_b[:]=0
   raw=obs['actor'].cpu().numpy().copy()
   lo,hi=layout.OBS['twist'];raw[:,lo:hi]=term.command.cpu().numpy()
   network=session if active else fallback
   x=(raw[:,layout.legacy_obs_index()] if network.get_inputs()[0].shape[1]==61 else raw).astype(np.float32)
   if args.reset_policy_history and active and i==round(start_s/u.step_dt):
    history_layout=layout.LEGACY_OBS if x.shape[1]==61 else layout.OBS
    history_lo,history_hi=history_layout['last_action'];x[:,history_lo:history_hi]=0
   if not active:
    x[:,-13:]=0
    if args.case=='crouch':x[:,-13]=.5
   s=session if active else fallback;a=s.run(None,{s.get_inputs()[0].name:x})[0]
   assert np.isfinite(x).all() and np.isfinite(a).all()
   full=torch.zeros((1,15),device=u.device);full[:,layout.legacy_action_index() if a.shape[1]==14 else list(range(15))]=torch.from_numpy(a).to(u.device);full[:,layout.MOUTH]=layout.MOUTH_CLOSED/cfg.actions['joint_pos'].scale
   obs,_,done,_=env.step(full);resets+=int(done.sum());target_ticks+=int(active)
   q=r.data.root_link_quat_w[0];upright=1-2*(q[1]**2+q[2]**2);tilt=float(torch.rad2deg(torch.acos(upright.clamp(-1,1))))
   if args.trace:trace_rows.append(dict(t=t,active=active,action=full[0].cpu().numpy().tolist(),joint_pos=r.data.joint_pos[0].cpu().numpy().tolist(),root_quat_w=q.cpu().numpy().tolist(),ball=u.scene['ball'].data.root_link_pos_w[0].cpu().numpy().tolist() if ball0 is not None else None))
   velocity_rows.append(r.data.root_link_lin_vel_b[0].cpu().numpy().copy())
   rows.append([t,float(r.data.root_link_pos_w[0,2]),tilt])
   if args.case=='pick':mouth_heights.append(float(r.data.site_pos_w[0,r.site_names.index('mouth_tip'),2]-u.scene.env_origins[0,2]))
   if writer and i%2==0:
    frame=u.render();frame=frame[0] if frame.ndim==4 else frame;writer.append_data(frame)
    if i==round(seconds/u.step_dt)//2:imageio.imwrite(video.with_suffix('.png'),frame)
finally:
 if writer:writer.close()
if args.trace:(OUT/(filename+'.trace.json')).write_text(json.dumps(dict(joint_names=r.joint_names,rows=trace_rows)))
result=dict(deployment_no_push=args.deployment_no_push,standby_policy=args.standby_policy,settle_seconds=args.settle_seconds,reset_policy_history_at_entry=args.reset_policy_history,speed_feedback=bool(observer),observer_profile=observer.profile if observer else None,behavior_duration_override=args.behavior_duration,file=filename,case=args.case,task=task,status='executed',seconds=seconds,seed=args.seed,active_policy_ticks=target_ticks,reset_count=resets,
 command_adapter=adapter.profile if adapter else None,requested_speed=args.speed,policy_path=str(policy_path),policy_sha256=hashlib.sha256(policy_path.read_bytes()).hexdigest(),action_scale=cfg.actions['joint_pos'].scale,physics='MuJoCo Warp+BAM, legacy plastic servos, canonical 61-to-65 mapping',
 initial_tilt_deg=initial_tilt,external_interval_pushes=any(v.mode=='interval' for v in cfg.events.values()),termination_mode='deployment without automatic fall reset; final pose is reported',min_height=min(x[1] for x in rows),max_tilt_deg=max(x[2] for x in rows),final_height=rows[-1][1],final_tilt_deg=rows[-1][2],
 displacement_xyz=(r.data.root_link_pos_w[0].cpu().numpy()-start).tolist(),video=None if args.no_video else str(video))
result['mean_body_velocity_after_4s']=np.mean(np.array(velocity_rows)[round(4/u.step_dt):],axis=0).tolist()
if mouth_heights:result['min_mouth_tip_height']=min(mouth_heights)
if ball0 is not None:result['ball_displacement_xyz']=(u.scene['ball'].data.root_link_pos_w[0].cpu().numpy()-ball0).tolist()
(OUT/(filename+'.json')).write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True);env.close()
