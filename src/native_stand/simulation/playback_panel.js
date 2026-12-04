/* Web-only input adapter. Reuses the existing /command owner; no physics loop.
 * Adapted from the historical Motion panel's physical-key mapping, focus guards,
 * bounded history and dark charts. The player applies the keyboard ramp.
 */
'use strict';
const $ = id => document.getElementById(id);
const state = {enabled:false, connected:false, paused:true, held:new Set(), pending:[],
  sending:false, resets:null, lastTime:null, scenes:'', driveEpoch:null,
  pointer:null, motionEnabled:true, commandHeight:null, requests:-1};
const history = [];
const aliases = {KeyW:'forward',ArrowUp:'forward',KeyS:'backward',ArrowDown:'backward',
  KeyA:'left',ArrowLeft:'left',KeyD:'right',ArrowRight:'right'};
function fmt(x, digits=3) {
  if(x === null || x === undefined || (typeof x==='number' && !Number.isFinite(x)))return '不可用';
  if(Array.isArray(x))return x.map(v=>fmt(v,digits)).join(' / ');
  return typeof x==='number'?x.toFixed(digits):String(x);
}
function report(text) {$('status').textContent=text;}
async function post(payload, keepalive=false) {
  const response=await fetch('/command',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify(payload),keepalive});
  const data=await response.json();
  if(!response.ok)throw Object.assign(Error(data.error || response.status),{rejected:response.status===400});
  return data;
}
// Coalesce only consecutive direction updates. Each discrete key press is a
// separate request, including two quick taps before the next telemetry poll.
async function drain() {
  if(state.sending)return;
  state.sending=true;
  try {
    while(state.pending.length) {
      const {payload,epoch}=state.pending.shift();
      if(epoch!==null&&epoch!==state.driveEpoch)continue;
      try {
        const data=await post(withEpoch(payload));
        render(data);
        report(data.applied?.jump_accepted===false?'跳跃请求已忽略，请等到可触发再按':
          payload.height_step_cm?'高度目标 '+fmt(data.applied.height,2)+' m':'命令已接收；实际采用值见反馈');
      }
      catch(error){
        report('发送失败：'+error.message);
        if(!error.rejected){state.pending=[];state.held.clear();resetStick();state.connected=false;paintKeys();}
      }
    }
  } finally {state.sending=false;}
}
function withEpoch(payload) {
  return state.driveEpoch===null?payload:{...payload,drive_epoch:state.driveEpoch};
}
function enqueue(payload, continuous=false) {
  const usesDrive=['vx','yaw','height','height_step_cm','keyboard_drive','jump','raise_height']
    .some(k=>k in payload);
  const change={payload,continuous,epoch:usesDrive?state.driveEpoch:null};
  if(continuous&&state.pending.at(-1)?.continuous)state.pending[state.pending.length-1]=change;
  else state.pending.push(change);
  void drain();
}
function editable(element) {
  return !!element && (element.isContentEditable || ['INPUT','SELECT','TEXTAREA'].includes(element.tagName));
}
function positive(id) {
  const value=Number($(id).value);
  if(!Number.isFinite(value)||value<=0)throw Error('按键速度必须是正有限值');
  return value;
}
function paintKeys() {
  document.querySelectorAll('[data-drive]').forEach(node=>node.classList.toggle('held',
    [...state.held].some(code=>aliases[code]===node.dataset.drive)));
  $('keyboard').textContent=state.enabled?'关闭键盘控制':'启用键盘控制';
  $('keyboard').setAttribute('aria-pressed',String(state.enabled));
  $('key-state').textContent=state.enabled?
    (state.held.size?'按键：'+[...state.held].join(' + ')+(state.paused?'（已暂停）':''):'键盘已启用；松键渐进归零'):
    '键盘未启用；先点击启用，再将焦点移出输入框。';
}
function movement() {
  const held=direction=>[...state.held].some(code=>aliases[code]===direction);
  const vx=Number(held('forward'))-Number(held('backward'));
  const yaw=Number(held('left'))-Number(held('right'));
  return {vx:vx?vx*positive('key-speed'):0, yaw:yaw?yaw*positive('key-yaw'):0};
}
function sendHeld() {
  try {enqueue({keyboard_drive:movement()},true);}
  catch(error){state.held.clear();enqueue({keyboard_drive:{vx:0,yaw:0}},true);report(error.message);}
  paintKeys();
}
function releaseKeys() {
  const stick=state.pointer!==null, held=state.held.size>0;
  state.held.clear();resetStick();
  if(stick)enqueue({vx:0,yaw:0},true);
  else if(held)enqueue({keyboard_drive:{vx:0,yaw:0}},true);
  paintKeys();
}
function command(payload) {
  state.held.clear();resetStick();paintKeys();
  if(payload.reset||'scene' in payload||payload.quit)state.pending=[];
  else state.pending=state.pending.filter(row=>!row.continuous&&!row.payload.jump);
  enqueue(payload);
}
function resetStick() {
  state.pointer=null;$('stick-knob').style.transform='';
}
function moveStick(event) {
  const rect=$('stick').getBoundingClientRect(), r=rect.width/2;
  const x=(event.clientX-rect.left-r)/r, y=(event.clientY-rect.top-r)/r;
  const scale=Math.max(1,Math.hypot(x,y));
  const turn=x/scale, speed=-y/scale;
  $('stick-knob').style.transform='translate('+(turn*(r-20))+'px,'+(-speed*(r-20))+'px)';
  try {enqueue({vx:speed*positive('key-speed'),yaw:-turn*positive('key-yaw')},true);}
  catch(error){resetStick();enqueue({vx:0,yaw:0},true);report(error.message);}
}
$('stick').addEventListener('pointerdown',event=>{
  if(state.paused||state.pointer!==null||!state.connected||event.button!==0)return;
  state.held.clear();paintKeys();state.pointer=event.pointerId;
  $('stick').setPointerCapture(event.pointerId);moveStick(event);
});
$('stick').addEventListener('pointermove',event=>{if(state.pointer===event.pointerId)moveStick(event);});
for(const type of ['pointerup','pointercancel','lostpointercapture']){
  $('stick').addEventListener(type,event=>{
    if(state.pointer===event.pointerId){resetStick();enqueue({vx:0,yaw:0},true);}
  });
}
$('raise').addEventListener('click',()=>enqueue({raise_height:true}));
const modelButtons={Motion:'model-motion',Stair:'model-stair',Recovery:'model-recovery',Auto:'model-auto'};
function selectModel(model) {
  const button=$(modelButtons[model]);
  if(!$('model-control').hidden&&!button.hidden&&!button.disabled)
    command({model_selection:model,stop:true});
}
function stepHeight(delta) {
  if(!$('height').disabled)enqueue({height_step_cm:delta});
  else report($('height-hint').textContent);
}
$('height-down').onclick=()=>stepHeight(-1);
$('height-up').onclick=()=>stepHeight(1);
for(const [model,id] of Object.entries(modelButtons)){
  $(id).addEventListener('click',()=>selectModel(model));
}
$('keyboard').addEventListener('click',()=>{
  state.enabled=!state.enabled;releaseKeys();$('keyboard').blur();
});
document.addEventListener('keydown',event=>{
  if(!state.enabled||!state.connected||event.isComposing||event.ctrlKey||event.metaKey||event.altKey||editable(event.target))return;
  const action=shortcuts[event.code];
  if(action){event.preventDefault();if(!event.repeat)action();return;}
  if(aliases[event.code]) {
    event.preventDefault();if(state.paused||!state.motionEnabled||event.repeat||state.held.has(event.code)||state.pointer!==null)return;
    state.held.add(event.code);sendHeld();
  }
});
const shortcuts={
  Space:()=>command({toggle_pause:true}),Escape:()=>command({paused:true,stop:true}),
  KeyR:()=>command({reset:true}),KeyQ:()=>stepHeight(-1),KeyE:()=>stepHeight(1),
  KeyM:()=>selectModel('Motion'),KeyJ:requestJump,KeyT:()=>selectModel('Stair'),
  KeyH:()=>{if(!$('stair-pad').hidden&&!$('raise').disabled)enqueue({raise_height:true});}
};
document.addEventListener('keyup',event=>{
  if(!state.held.has(event.code))return;
  event.preventDefault();state.held.delete(event.code);sendHeld();
});
window.addEventListener('blur',()=>releaseKeys());
document.addEventListener('visibilitychange',()=>{if(document.hidden)releaseKeys();});
document.addEventListener('focusin',event=>{if(editable(event.target))releaseKeys();});
window.addEventListener('pagehide',()=>{
  const neutral=state.pointer!==null?{vx:0,yaw:0}:state.held.size?{keyboard_drive:{vx:0,yaw:0}}:null;
  if(neutral){state.held.clear();resetStick();void post(withEpoch(neutral),true).catch(()=>{});}
});
$('send').addEventListener('click',()=>{
  const values={vx:Number($('vx').value),yaw:Number($('yaw').value)};
  if(!$('height').disabled)values.height=Number($('height').value);
  if(Object.values(values).some(v=>!Number.isFinite(v))){report('命令必须是有限数值');return;}
  command(values);
});
for(const [id,payload] of Object.entries({pause:{paused:true,stop:true},resume:{paused:false},
  stop:{stop:true},'pad-stop':{stop:true},reset:{reset:true,stop:true},quit:{quit:true,stop:true}})) {
  $(id).addEventListener('click',()=>command(payload));
}
$('spawn').addEventListener('click',()=>command({scene:$('scene').value}));
document.querySelectorAll('[data-drive]').forEach(button=>button.addEventListener('click',()=>{
  if(state.paused||!state.connected)return;
  try {const dir=button.dataset.drive;command({keyboard_drive:{
    vx:dir==='forward'?positive('key-speed'):dir==='backward'?-positive('key-speed'):0,
    yaw:dir==='left'?positive('key-yaw'):dir==='right'?-positive('key-yaw'):0}});}
  catch(error){report(error.message);}
}));
function draw(id, rows) {
  const canvas=$(id),scale=window.devicePixelRatio||1;
  const w=Math.max(1,Math.round(canvas.clientWidth*scale)),h=Math.max(1,Math.round(canvas.clientHeight*scale));
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
  const ctx=canvas.getContext('2d');ctx.clearRect(0,0,w,h);
  if(!history.length)return;
  const values=history.flatMap(p=>rows.map(r=>r.get(p))).filter(Number.isFinite);
  if(!values.length)return;
  let lo=Math.min(...values),hi=Math.max(...values),pad=Math.max((hi-lo)*.15,.01);lo-=pad;hi+=pad;
  const left=48*scale,right=w-10*scale,top=12*scale,bottom=h-25*scale;
  ctx.font=`${10*scale}px system-ui`;ctx.textAlign='right';
  for(let i=0;i<=4;i++){const y=top+(bottom-top)*i/4;ctx.strokeStyle='#26364b';ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(right,y);ctx.stroke();ctx.fillStyle='#94a6bc';ctx.fillText((hi-(hi-lo)*i/4).toFixed(2),left-5*scale,y+3*scale);}
  const end=history.at(-1).time,start=Math.max(history[0].time,end-30),span=Math.max(end-start,.5);
  ctx.textAlign='left';ctx.fillText(`${start.toFixed(1)} s`,left,h-5*scale);ctx.textAlign='right';ctx.fillText(`${end.toFixed(1)} s`,right,h-5*scale);
  for(const row of rows){ctx.strokeStyle=row.color;ctx.lineWidth=1.5*scale;ctx.setLineDash(row.dash?[5*scale,4*scale]:[]);ctx.beginPath();let open=false;
    for(const p of history){const v=row.get(p);if(!Number.isFinite(v)){open=false;continue;}const x=left+(p.time-start)/span*(right-left),y=bottom-(v-lo)/(hi-lo)*(bottom-top);if(!open)ctx.moveTo(x,y);else ctx.lineTo(x,y);open=true;}ctx.stroke();}ctx.setLineDash([]);
}
function curves(){for(const [field,index]of [['vx',0],['yaw',1],['height',2]])draw(field+'-chart',[
  {get:p=>p[field],color:'#68adff'},{get:p=>p.command?.[index],color:'#ffc477',dash:true}]);
  draw('posture-chart',[{get:p=>p.roll,color:'#68adff'},{get:p=>p.pitch,color:'#53d6a0'}]);}
function render(data) {
  if(state.connected&&(data.requests<state.requests||(state.driveEpoch!==null&&data.drive_epoch<state.driveEpoch)))return;
  const t=data.telemetry||{};
  state.requests=data.requests;
  if(state.driveEpoch!==null&&state.driveEpoch!==data.drive_epoch){
    resetStick();state.held.clear();
    state.pending=state.pending.filter(row=>row.epoch===null||row.epoch===data.drive_epoch);
    $('vx').value='0';$('yaw').value='0';
  }
  if(data.stair_manual&&state.driveEpoch===null){$('key-speed').value='1.60';$('key-yaw').value='0.35';}
  state.driveEpoch=data.drive_epoch;
  state.paused=!!data.paused;state.connected=true;
  if(data.stair_manual){
    $('stair-pad').hidden=false;
    $('model-control').hidden=false;
    $('model-badge').hidden=false;
    $('title-actor').textContent='Stair';
    document.title='Stair · MuJoCo控制台';
    $('panel-subtitle').textContent='两级实体台阶 · '+(data.recording?'遥测保存中':'仅内存数据');
    const selected=data.requested_model_selection??'Auto';
    const locked=selected!=='Auto';
    const pending=t.model_selection!==selected || (locked && (t.owner!==selected || !t.active_model));
    const badge=t.active_model??'等待首包';
    if($('active-model').textContent!==badge)$('active-model').textContent=badge;
    $('model-badge').dataset.owner=t.active_model?t.owner:'';
    for(const [model,id] of Object.entries(modelButtons)){
      $(id).setAttribute('aria-pressed',String(model===selected));
    }
    $('model-switch-note').textContent=pending?
      (data.paused?'选模已排队，点击继续后生效':'等待 V4 采用新目标') :
      (locked?'手动锁定 '+selected+'，不自动交接':'自动接力；可随时直接指定模型');
    $('raise').disabled=state.paused||t.raise_block!==null;
    $('stair-hint').textContent=locked?(t.owner==='Stair'?'Stair 采用固定 0.25 m 合同':'Motion 由飞手操控'):
      t.rise_remaining_ms>0?'抬升剩余 '+t.rise_remaining_ms+' ms':
      t.second_armed?'二阶已待触发：保持前推至主轮触阶':
      t.passed_steps===1&&t.rise_remaining_ms===0?'抬升指令完成；松杆后重新前推':
      t.raise_block??'可以抬升；按 H 或点击按钮';
  }
  const relayModels={motion:'Motion',jump:'Jump',stair:'Stair',recovery:'Recovery'};
  const jumpOwner=relayModels[t.owner];
  const mixed=Array.isArray(data.model_selections);
  const desired=data.requested_model_selection;
  const stairAuto=!!data.stair_c_variant&&desired==='Auto';
  $('jump').hidden=mixed;
  $('model-jump').hidden=!mixed;
  $('model-control').hidden=!mixed&&!data.stair_manual;
  $('model-auto').hidden=mixed&&!data.stair_c_variant;
  $('model-recovery').hidden=!mixed;
  $('jump').disabled=!data.jump_supported||state.paused||data.jump_ready!==true;
  if($('jump').disabled)state.pending=state.pending.filter(row=>!row.payload.jump);
  if(data.jump_supported){
    $('model-badge').hidden=false;
    $('active-model').textContent=jumpOwner??'等待首包';
    $('model-badge').dataset.owner=jumpOwner??'';
    $('title-actor').textContent='Jump 接力';
    document.title='Jump 接力 · '+data.backend;
    $('panel-subtitle').textContent=(stairAuto?'Motion → Stair → Motion':'Motion → Jump → Motion')+' · '+data.backend;
    const hint=t.jump_block==='jump'?'Jump 接管剩余 '+t.jump_remaining_ms+' ms':
      t.jump_block==='return_blend'?'Motion 已接回 · 插值剩余 '+t.return_blend_remaining_ms+' ms':
      t.jump_block==='history'?'等待真实历史 '+t.jump_history_frames+'/5':
      t.jump_block==='select_motion'?'先切回 Motion，再等待五帧历史':
      t.jump_block==='stair_auto'?'退出 Stair C 自动并切回 Motion 后可跳跃':
      t.jump_block==='pending'?'等待下一个策略周期':
      data.jump_ready?'可触发：点击跳跃，或启用键盘后按 J':'等待播放器读回';
    $('jump-hint').textContent=state.paused
      ?(data.jump_ready?'已暂停 · 继续后可触发':'已暂停 · '+hint):hint;
  } else $('jump-hint').textContent='当前模型未启用接力跳跃';
  if(data.stair_c_variant){
    $('model-motion').textContent='纯 Motion · M';
    $('model-auto').textContent='Stair C 自动';
  }
  state.motionEnabled=!mixed||(desired==='Motion'&&(t.policy_owner==='motion'||t.policy_owner==='jump'))
    ||(stairAuto&&!t.model_switch_block&&t.owner==='motion'&&!!t.stair_c);
  const height=$('height'), bound=data.height_bounds;
  if(state.commandHeight!==data.height&&document.activeElement!==height){
    height.value=String(data.height);state.commandHeight=data.height;
  }
  height.min=bound[0];height.max=bound[1];
  height.disabled=$('height-up').disabled=$('height-down').disabled=!!data.height_block;
  $('height-hint').textContent=data.height_block??'指令范围 '+fmt(bound[0],2)+'–'+fmt(bound[1],2)+' m';
  for(const id of ['vx','yaw','send'])$(id).disabled=!state.motionEnabled;
  document.querySelectorAll('[data-drive]').forEach(b=>{b.disabled=!state.motionEnabled;});
  if(mixed){
    $('model-jump').disabled=$('jump').disabled;
    const switchingBlocked=!!t.model_switch_block;
    for(const [model,id] of Object.entries(modelButtons)){
      const b=$(id);
      b.hidden=!data.model_selections.includes(model);
      b.disabled=data.available_models?!data.available_models.includes(model):switchingBlocked;
      b.setAttribute('aria-pressed',String(model==='Auto'?stairAuto:!stairAuto&&jumpOwner===model));
    }
    $('model-switch-note').textContent=t.model_switch_block==='stair_c_fault'?'Stair C 保护暂停：可切回纯 Motion，或重生':
      t.model_switch_block==='stair_c_busy'?'Stair C 正在接管或交回；可用 M 切回纯 Motion':
      switchingBlocked?'等待 Jump 自动交回与插值完成':
      stairAuto?'Stair C '+data.stair_c_variant+' · 高度设 0.40 m 后前推超过 1.20 m/s；接回会清杆':
      desired!==jumpOwner||t.stair_c_auto&&desired==='Motion'
        ?(data.paused?'已选 '+desired+'；继续后采用':'等待 V4 采用 '+desired+' 首包'):
      desired==='Motion'?'纯 Motion；不会自动触阶切换。切回时速度归零，高度取实测值':
      '在同一场地切换，速度指令归零；Stair / Recovery 使用固定指令';
  }
  $('mode').textContent=data.paused?'已暂停 · 点击继续':'运行中';
  $('mode').style.color=data.paused?'var(--amber)':'var(--green)';
  $('pause').disabled=data.paused;$('resume').disabled=!data.paused;
  $('error').textContent=data.error?'故障：'+data.error:'';
  $('actual-vx').textContent=fmt(t.vx);$('actual-yaw').textContent=fmt(t.yaw);$('actual-height').textContent=fmt(t.height);
  for(const [id,index]of [['vx',0],['yaw',1],['height',2]])$('command-'+id).textContent='实际采用 '+fmt(t.adopted_command?.[index]);
  $('posture').textContent=fmt([t.roll,t.pitch]);$('terrain').textContent=t.terrain??'不可用';
  $('contacts').textContent=[t.contact_geometric_left,t.contact_geometric_right].map(v=>v===true?'接触':v===false?'离地':'不可用').join(' / ');
  const sceneKey=JSON.stringify(data.scenes);
  if(sceneKey!==state.scenes){
    const labels={flat:'平地',platform_drop:'平台下坡',downhill_top:'十级下阶 · 顶层'};
    const options=data.scenes.map(s=>{const o=document.createElement('option');o.value=s;o.textContent=labels[s]??s;return o;});
    $('scene').replaceChildren(...options);
    if(data.scenes.includes(t.spawn))$('scene').value=t.spawn;
    state.scenes=sceneKey;
  }
  if(data.keyboard_ramp)$('keyboard-ramp').textContent=
    '仿真加减速：前进 '+data.keyboard_ramp.vx_accel_m_s2+' m/s²，转向 '+data.keyboard_ramp.yaw_accel_rad_s2+' rad/s²';
  const rows=[['指令目标 vx / yaw / height',[data.target.vx,data.target.yaw,data.height]],['策略实际采用命令',t.adopted_command],
    ['位置 X / Y m',t.position_xy],['当前地形',t.terrain],['最近重置区域',t.spawn],['仿真时间 s / 步数 / reset',[t.simulation_time_s,t.steps,t.resets]],
    ['实时倍率（1× = 实时）',data.paused?'已暂停':Number.isFinite(t.real_time_factor)?t.real_time_factor.toFixed(2)+'×':null],
    ['控制归属',data.stair_manual?(t.active_model??'等待首包'):(jumpOwner??t.owner)],['求解器profile',t.solver_profile],['保存数据',data.recording?'是':'否']];
  if(t.keyboard_command)rows.splice(1,0,['斜坡后 vx / yaw',t.keyboard_command]);
  if(data.jump_supported)rows.push(['最近接棒',t.events?.map(e=>
    ({motion:'Motion',jump:'Jump'}[e.owner]??e.owner)+' @ '+fmt(e.tick/1000)+' s').join(' → ')||'尚未触发']);
  if(mixed)rows.push(['最近采用模型',t.model_events?.slice(-4).map(e=>
    relayModels[e.owner]+' @ '+fmt(e.tick/1000)+' s').join(' → ')||'等待首包']);
  if(t.active_actor_sha256)rows.push(['实际 Actor SHA',t.active_actor_sha256.slice(0,12)]);
  if(data.stair_c_variant)rows.push(['自动切换',t.stair_c_auto?'Stair C 已启用':
    stairAuto?'等待开始':'已关闭']);
  if(t.motion_handoff)rows.push(['切回 Motion 高度（实测 / 指令）',
    [t.motion_handoff.measured_height_m,t.motion_handoff.commanded_height_m]]);
  if(t.stair_c_exit)rows.push(['Stair C 最近退出',
    (t.stair_c_exit.reason==='stair_pose'?'Stair 姿态保护':'Motion 姿态未满足 C 准入')
      +' · 退回纯 Motion，仿真继续']);
  if(t.stair_c)rows.push(
    ['Stair C · 版本 / 阶段',t.stair_c.variant+' / '+(['待进入','Stair','交回'][t.stair_c.phase]??'退出')],
    ['Stair C · 准入 / 估算承重 ms',[t.stair_c.can_enter?'可进入':'未满足',t.stair_c.loaded_ms]],
    ['Stair C · 撞击 / Stair 采用 / Motion 采用 ms',[t.stair_c.impact_ms,t.stair_c.stair_adopted_ms,t.stair_c.motion_adopted_ms]]);
  if(data.stair_manual)rows.push(
    ['已交回的台阶数',t.passed_steps],['相对台阶法线航向 °',t.heading_deg],
    ['距首棱后轮最小余量 cm',Number.isFinite(t.rear_margin_m)?100*t.rear_margin_m:null],
    ['台面承重窗口 ms',t.return_dwell_ms],['第二立面已脱离',t.second_wall_clear?'是':'否'],
    ['两个立面接触力 N',t.wall_force_N]);
  $('metrics').replaceChildren(...rows.map(([k,v])=>{const tr=document.createElement('tr');for(const x of[k,fmt(v)]){const td=document.createElement('td');td.textContent=x;tr.append(td);}return tr;}));
  $('detail').textContent=JSON.stringify(Object.fromEntries(['q','dq','raw','requested','adopted','motor','NET'].map(k=>[k,t[k]??null])),null,2);
  if(state.resets!==t.resets || (state.lastTime!==null&&t.simulation_time_s<state.lastTime)){history.length=0;state.lastTime=null;}
  state.resets=t.resets;
  if(Number.isFinite(t.simulation_time_s)&&state.lastTime!==t.simulation_time_s){history.push({...t,time:t.simulation_time_s,command:t.adopted_command});state.lastTime=t.simulation_time_s;while(history.length>300||history[0].time<t.simulation_time_s-30)history.shift();curves();}
  paintKeys();
}
async function poll(){try{const response=await fetch('/telemetry',{cache:'no-store'});if(!response.ok)throw Error(response.status);render(await response.json());}
  catch(error){if(state.connected)releaseKeys();state.connected=false;$('jump').disabled=$('model-jump').disabled=true;$('mode').textContent='连接断开';if(!$('model-badge').hidden){$('active-model').textContent='读回断开';$('model-badge').dataset.owner='';}report('连接断开；最后命令可能仍被保持：'+error.message);}setTimeout(poll,200);}
window.addEventListener('resize',curves);void poll();

function requestJump() {if(state.connected&&!$('jump').disabled)enqueue({jump:true});}
$('jump').onclick=()=>{requestJump();$('jump').blur();};
$('model-jump').onclick=()=>{requestJump();$('model-jump').blur();};
