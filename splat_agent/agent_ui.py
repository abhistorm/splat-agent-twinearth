"""Agentic Chat section injected into the TwinEarth.ai dashboard."""

AGENT_SECTION = r"""
<section class=card id=agentChat><span class=seclabel>Agentic AI · Chat Control Centre</span>
<h2>Just Say It. TwinEarth.ai Understands, Plans, Runs, Checks and Repairs.</h2>
<p><b>Advanced, nothing pre-made:</b> no sample result and no ready model is stored here. Write anything in chat, ek school banao ped aur car ke saath, red helicopter banao, village banao nadi ke saath, and exactly that will be built, not a selected model. Or tap one model below. TwinEarth.ai chooses realistic proportions itself, generates a detailed 3D model live on this website, and shows structured proof with a verifier and tool trace. You are never asked to fill width, depth, height or floors.</p>
<p>No tool boxes to learn. Write one plain request, like talking to a person.
The system chooses its own internal models, creates a missing operation when
needed, updates parameters itself, suggests corrections and shows proof.
Numbers come from TwinEarth.ai tools.</p>
<style>
#agentChat .aglog{display:grid;gap:.7rem;max-height:460px;overflow:auto;padding:.4rem}
#agentChat .agmsg{border:1px solid var(--line);border-radius:12px;padding:.8rem 1rem;background:rgba(255,255,255,.025);white-space:pre-wrap}
#agentChat .agmsg.me{background:rgba(45,212,191,.1);border-color:#23544b;margin-left:12%}
#agentChat .agmsg.ai{margin-right:6%}
#agentChat .agplan{display:grid;gap:.3rem;margin:.6rem 0}
#agentChat .agplan div{color:var(--mut);font-size:.9rem}
#agentChat .agplan b{color:var(--acc)}
#agentChat .agchips{display:flex;flex-wrap:wrap;gap:.45rem;margin:.6rem 0}
#agentChat .agchips button{background:#182635;color:var(--ink);border:1px solid var(--line);font-weight:600}
#agentChat .agrow{display:flex;gap:.5rem}#agentChat .agrow input{flex:1}
#agentChat .agout{margin-top:1rem;display:none}
#agentChat canvas.agc{width:100%;height:340px;background:#08121c;border:1px solid var(--line);border-radius:12px;touch-action:none}
#agentChat .agdrop{border:2px dashed #2f5b52;border-radius:14px;padding:1.4rem;text-align:center;color:var(--mut);background:rgba(45,212,191,.05)}
#agentChat .agdrop.over{border-color:var(--acc);color:#fff}
#agentChat .bar{height:18px;border-radius:6px;background:linear-gradient(90deg,var(--acc),var(--acc2));margin:.25rem 0 .6rem}
#agentChat .conf{color:var(--gold);font-weight:700}
@media(max-width:640px){#agentChat .agrow{flex-direction:column}#agentChat .agmsg.me{margin-left:0}#agentChat .agmsg.ai{margin-right:0}}
</style>
<div class=aglog id=agLog aria-live=polite></div>
<div class=agchips id=agChips></div>
<div class=agrow>
<input id=agInput placeholder="Write your goal in your own words" aria-label="Ask TwinEarth.ai">
<button type=button id=agMic title="Speak your request">🎙 Voice</button>
<button type=button id=agSend>Send</button>
<button type=button id=agReport>Download Report</button>
</div>
<div class=agout id=agOut></div>

<div id=agImport style="display:none;margin-top:1rem">
<h3>Import Images</h3>
<div class=agdrop id=agDrop>Please drag your images here, or tap to choose.<br>
One photo makes an instant 3D model. Many overlapping photos make a fused model.
<input type=file id=agFiles accept="image/*" multiple style="margin-top:.8rem"></div>
<div id=agImportOut style="margin-top:1rem"></div>
</div>

<div id=liveBuilder style="margin-top:1.6rem">
<h3>Advanced 3D Models — Chat Me Jo Bolo Wahi Banega</h3>
<p>Chat me kuch bhi likho, school, mandir, helicopter, village, castle near a lake, wahi banega, selected model nahi. Ya tap a model and TwinEarth.ai builds it live, like a real place:
detailed facade, windows, balconies, trees, road and cars for a building;
crop rows with individual plants for a field. Realistic proportions are
chosen by the system itself. Nothing to fill, nothing pre-made, and every
tap generates a fresh variation. Rotate it, zoom it, download GLB and PLY.</p>
<style>
#liveBuilder .lbgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:.6rem;margin:.8rem 0}
#liveBuilder .lbgrid button{text-align:left;padding:.85rem .95rem;border-radius:14px;background:linear-gradient(160deg,#17303a,#101d29);border:1px solid #2b4a52;color:var(--ink);cursor:pointer}
#liveBuilder .lbgrid button:hover{border-color:var(--acc);transform:translateY(-1px)}
#liveBuilder .lbgrid b{display:block;font-size:1.02rem}
#liveBuilder .lbgrid span{display:block;color:var(--mut);font-size:.82rem;margin-top:.25rem;line-height:1.35}
#agentChat canvas.agc{background:linear-gradient(180deg,#0d2b3d 0%,#0a1c2a 55%,#08121c 100%)}
</style>
<div class=lbgrid id=lbGrid>
<button type=button data-lbtype=building><b>Building</b><span>Facade, balconies, plaza, road, cars</span></button>
<button type=button data-lbtype=house><b>House</b><span>Tiled roof, porch, garage, garden</span></button>
<button type=button data-lbtype=field><b>Field Crop</b><span>Crop rows, irrigation, shed, trees</span></button>
<button type=button data-lbtype=street><b>Street</b><span>Shops, cars, lamps, traffic light</span></button>
<button type=button data-lbtype=tree><b>Tree</b><span>Branched trunk, leaf clusters, park</span></button>
<button type=button data-lbtype=plant><b>Plant</b><span>Pot, branching stems, shaped leaves</span></button>
<button type=button data-lbtype=terrain><b>Terrain</b><span>Peaks, lake, pine forest, rocks</span></button>
<button type=button data-lbtype=chair><b>Chair</b><span>Wood, cushion, rug, side table</span></button>
</div>
<p id=lbStatus class=status>Tap any model above. It will appear here in a few seconds.</p>
<canvas class=agc id=agViewer width=900 height=520></canvas>
<p id=agViewerName class=status>Empty viewer. Tap a model above, or import your photo for a model of the real object.</p>
<p id=lbDownloads></p>
<div id=lbResult></div>
</div>

<details style="margin-top:1.2rem"><summary>TwinEarth.ai Knowledge Base — tools the agent controls</summary>
<div id=agKnowledge style="margin-top:.8rem"></div></details>
</section>
<script>
(function(){
var log=document.getElementById('agLog'),input=document.getElementById('agInput'),
out=document.getElementById('agOut'),chips=document.getElementById('agChips');
function esc(s){return String(s==null?'':s).replace(/[&<>"']/g,function(c){return{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]})}
function msg(text,who){var d=document.createElement('div');d.className='agmsg '+who;d.textContent=text;log.appendChild(d);log.scrollTop=log.scrollHeight;return d}
function setChips(list){chips.innerHTML='';(list||[]).forEach(function(s){var b=document.createElement('button');b.type='button';b.textContent=s;b.onclick=function(){ask(s)};chips.appendChild(b)})}
setChips(['Ek school banao ped aur car ke saath','Red helicopter banao',
 'Village banao nadi aur pul ke saath','Castle on a mountain near a lake',
 'Make a building 3D','Make a field crop 3D',
 'Building height','Import image and make 3D model',
 'Points to polygon to 3D and Excel sheet',
 'Rain, landslide and flood risk','Compare two rain scenarios',
 'Drone survey plan','Check capture quality','Earthwork volume',
 'Vegetation health','Light is too much, fix parameters',
 'Output looks wrong, find and fix it','What can you do?']);
function table(obj){var h='<table>';for(var k in obj)h+='<tr><td>'+esc(k)+'</td><td>'+esc(typeof obj[k]==='object'?JSON.stringify(obj[k]):obj[k])+'</td></tr>';return h+'</table>'}
function showOut(r){
 r=r||{};
 var d=(r.data&&typeof r.data==='object')?r.data:{};
 var acts=Array.isArray(r.actions)?r.actions:[];
 out.style.display='block';var h='';
 if(r.plan&&r.plan.length){h+='<div class=agplan>'+r.plan.map(function(p){return '<div><b>✓</b> '+esc(p.step)+'</div>'}).join('')+'</div>'}
 if(r.confidence)h+='<p class=conf>Confidence: '+r.confidence+'%</p>';
 if(acts.indexOf('needs_input')>=0){
   h+='<h3>I need this from you</h3><div class=agplan>'
     +(d.needs_input||[]).map(function(x){return '<div><b>→</b> '+esc(x)+'</div>'}).join('')
     +'</div><p class=status>No pre-made result is shown. Give this input and I generate it live.</p>';
   setTimeout(function(){input.focus()},80);
 }
 if(acts.indexOf('open_live_builder')>=0){
   setTimeout(function(){document.getElementById('liveBuilder').scrollIntoView({behavior:'smooth',block:'center'})},80);
 }
 if(acts.indexOf('run_live_builder')>=0){
   var buildSpec=d.spec||((d.parts||[]).map(function(pt){
     return pt.data&&pt.data.spec}).filter(Boolean)[0]);
   if(buildSpec)setTimeout(function(){runLiveBuilder(buildSpec)},80);
 }
 if(acts.indexOf('show_height')>=0){
   h+='<h3>Height proof</h3>'
     +(d.ground_point_m!=null?'<p>Ground point '+d.ground_point_m+' m</p><div class=bar style="width:45%"></div>':'')
     +(d.roof_point_m!=null?'<p>Roof point '+d.roof_point_m+' m</p><div class=bar style="width:100%"></div>':'')
     +'<p><b>Height = '+d.height_m+' m ('+d.height_ft+' ft)</b></p>'+table((d.methods||[]).map(function(m){return m.name+': '+m.height_m+' m, '+m.basis}).reduce(function(o,s,i){o['Method '+(i+1)]=s;return o},{}));
 }
 if(acts.indexOf('show_polygon')>=0){
   h+='<h3>Polygon to 3D</h3><canvas class=agc id=agPoly width=900 height=420></canvas>'
     +table({area_m2:d.area_m2,perimeter_m:d.perimeter_m,height_m:d.height_m,volume_m3:d.volume_m3,centroid:(d.centroid||[]).join(', ')})
     +'<p><button type=button id=agCsv>Download Excel Sheet (CSV)</button></p>';
 }
 if(acts.indexOf('show_simulation')>=0){
   h+='<h3>Rain to Landslide to Flood Simulation, 24 hours</h3><canvas class=agc id=agSim width=900 height=420></canvas>'
     +table({place:d.place,rain_mm:d.rain_mm,soil:d.soil_before_pct+'% to '+d.soil_after_pct+'%',
       landslide_risk:d.landslide_risk_pct+'% '+d.landslide_level,runoff_mm:d.runoff_mm,
       river_rise_m:d.river_rise_m,flood_risk:d.flood_risk_pct+'% '+d.flood_level})
     +'<div class=agplan>'+(d.parameter_updates||[]).map(function(s){return '<div><b>→</b> '+esc(s)+'</div>'}).join('')+'</div>';
 }
 if(acts.indexOf('show_parameters')>=0){
   h+='<h3>Parameters I updated myself</h3><h4>Before</h4>'+table(d.before)+'<h4>After</h4>'+table(d.after)
     +'<p><button type=button onclick="document.getElementById(\'agInput\').value=\'apply\';document.getElementById(\'agSend\').click()">Apply These Parameters</button></p>';
 }
 if(acts.indexOf('show_repair')>=0){
   h+='<h3>Repair check</h3>'+table({detected:d.detected,cause:d.cause,correction:d.correction,
     before_error_m:d.before_error_m,after_error_m:d.after_error_m==null?'not applied yet':d.after_error_m})
     +'<p>Before error</p><div class=bar style="width:100%"></div><p>After error</p><div class=bar style="width:'+(d.applied?13:100)+'%"></div>'
     +(d.applied?'':'<p><button type=button onclick="document.getElementById(\'agInput\').value=\'apply\';document.getElementById(\'agSend\').click()">Apply Correction</button></p>');
 }
 if(acts.indexOf('open_import')>=0){
   var imp=document.getElementById('agImport');imp.style.display='block';
   setTimeout(function(){imp.scrollIntoView({behavior:'smooth',block:'center'})},80);
 }
 if(acts.indexOf('show_compare')>=0){
   var A=d.scenario_a,B=d.scenario_b;
   h+='<h3>Scenario compare: '+A.rain_mm+' mm vs '+B.rain_mm+' mm</h3><table>'
     +'<tr><td>Measure</td><td>'+A.rain_mm+' mm</td><td>'+B.rain_mm+' mm</td><td>Difference</td></tr>'
     +[['Soil after %','soil_after_pct'],['Landslide risk %','landslide_risk_pct'],
       ['Runoff mm','runoff_mm'],['River rise m','river_rise_m'],['Flood risk %','flood_risk_pct']]
       .map(function(x){return '<tr><td>'+x[0]+'</td><td>'+A[x[1]]+'</td><td>'+B[x[1]]
         +'</td><td>'+d.delta_b_minus_a[x[1]]+'</td></tr>'}).join('')+'</table>'
     +'<p class=conf>Higher risk scenario: '+d.higher_risk_mm+' mm</p>';
 }
 if(r.intent==='compound'&&d.parts){
   h+='<h3>All goals, one by one</h3>'+d.parts.map(function(pt,i){
     return '<div class=agmsg ai><b>Goal '+(i+1)+' · '+esc(pt.intent)+'</b><br>'+esc(pt.answer)
       +(pt.confidence?'<br><span class=conf>Confidence '+pt.confidence+'%</span>':'')+'</div>'}).join('');
 }
 if(acts.indexOf('show_generic')>=0){
   var rows={};for(var kk in d){if(typeof d[kk]!=='object')rows[kk]=d[kk]}
   h+='<h3>Result</h3>'+table(rows);
   if(d.fixes)h+='<div class=agplan>'+d.fixes.map(function(f){return '<div><b>→</b> '+esc(f)+'</div>'}).join('')+'</div>';
   if(d.readiness_score!=null)h+='<p>Readiness</p><div class=bar style="width:'+d.readiness_score+'%"></div>';
 }
 if(r.verifier)h+='<p class=status>Verifier: '+(r.verifier.passed?'all checks passed':'check the limits below')
   +' · '+(r.verifier.checks||[]).map(function(c){return (c.ok?'✓ ':'✗ ')+esc(c.name)}).join(' · ')+'</p>';
 if(r.trace)h+='<p class=status>Tool trace: '+esc(r.trace.tool||'agent')+' · '+r.trace.ms+' ms'
   +(r.trace.memory_used?' · memory of last task used':'')+'</p>';
 if(r.limits&&r.limits.length)h+='<p class=status>'+r.limits.map(esc).join('<br>')+'</p>';
 out.innerHTML=h;
 if(acts.indexOf('show_polygon')>=0)drawPoly(d);
 if(acts.indexOf('show_simulation')>=0)drawSim(d);
 var csv=document.getElementById('agCsv');
 if(csv)csv.onclick=function(){var a=document.createElement('a');
   a.href=URL.createObjectURL(new Blob([d.csv],{type:'text/csv'}));
   a.download='twinearth-polygon-3d.csv';a.click()};
 out.scrollIntoView({behavior:'smooth',block:'nearest'});
}
function drawPoly(d){
 var cv=document.getElementById('agPoly'),ctx=cv.getContext('2d'),poly=d.polygon;
 var xs=poly.map(function(p){return p[0]}),ys=poly.map(function(p){return p[1]});
 var minx=Math.min.apply(0,xs),maxx=Math.max.apply(0,xs),miny=Math.min.apply(0,ys),maxy=Math.max.apply(0,ys);
 var s=Math.min(760/(maxx-minx||1),300/(maxy-miny||1));
 function P(p,up){return [70+(p[0]-minx)*s,360-(p[1]-miny)*s-(up?d.height_m*s*.55:0)]}
 ctx.clearRect(0,0,900,420);
 for(var i=0;i<poly.length;i++){var a=P(poly[i]),b=P(poly[(i+1)%poly.length]),
   a2=P(poly[i],1),b2=P(poly[(i+1)%poly.length],1);
   ctx.fillStyle='rgba(56,189,248,.35)';ctx.strokeStyle='#38bdf8';
   ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.lineTo(b2[0],b2[1]);ctx.lineTo(a2[0],a2[1]);ctx.closePath();ctx.fill();ctx.stroke()}
 ctx.beginPath();poly.forEach(function(p,i){var q=P(p,1);i?ctx.lineTo(q[0],q[1]):ctx.moveTo(q[0],q[1])});
 ctx.closePath();ctx.fillStyle='rgba(45,212,191,.55)';ctx.fill();ctx.strokeStyle='#2dd4bf';ctx.stroke();
 ctx.fillStyle='#fff';ctx.font='20px sans-serif';
 ctx.fillText('Area '+d.area_m2+' m² · Height '+d.height_m+' m · Volume '+d.volume_m3+' m³',60,40);
 poly.forEach(function(p,i){var q=P(p,1);ctx.fillStyle='#fbbf24';ctx.beginPath();ctx.arc(q[0],q[1],5,0,7);ctx.fill();
   ctx.fillStyle='#fff';ctx.fillText('P'+(i+1),q[0]+8,q[1])});
}
function drawSim(d){
 var cv=document.getElementById('agSim'),ctx=cv.getContext('2d'),t0=performance.now();
 function frame(now){
   var t=((now-t0)/9000)%1,fr=d.frames[Math.min(d.frames.length-1,Math.floor(t*d.frames.length))];
   ctx.clearRect(0,0,900,420);
   var g=ctx.createLinearGradient(0,0,0,420);g.addColorStop(0,'#0b2536');g.addColorStop(1,'#08121c');
   ctx.fillStyle=g;ctx.fillRect(0,0,900,420);
   ctx.strokeStyle='rgba(125,211,252,.75)';ctx.lineWidth=2;
   for(var i=0;i<130;i++){var x=(i*67+now*.25)%900,y=(i*43+now*.55)%300;
     ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x-7,y+22);ctx.stroke()}
   ctx.fillStyle='#2f5d3a';ctx.beginPath();ctx.moveTo(0,420);ctx.lineTo(0,300);
   ctx.lineTo(360,110);ctx.lineTo(620,260);ctx.lineTo(900,330);ctx.lineTo(900,420);ctx.closePath();ctx.fill();
   if(d.landslide_risk_pct>45){ctx.fillStyle='rgba(180,120,60,'+(.25+.6*t)+')';
     ctx.beginPath();ctx.moveTo(330,130);ctx.lineTo(430,240);ctx.lineTo(520,300);ctx.lineTo(390,210);ctx.closePath();ctx.fill();
     ctx.fillStyle='#fff';ctx.font='bold 19px sans-serif';ctx.fillText('Landslide risk '+d.landslide_risk_pct+'%',350,105)}
   var water=420-(30+fr.river_rise_m*38);
   ctx.fillStyle='rgba(37,99,235,.78)';ctx.fillRect(0,water,900,420-water);
   ctx.fillStyle='#fff';ctx.font='bold 21px sans-serif';
   ctx.fillText(d.place+' · Hour '+fr.hour+' · Rain so far '+fr.rain_mm_so_far+' mm',28,38);
   ctx.font='19px sans-serif';
   ctx.fillText('Soil moisture '+fr.soil_moisture_pct+'% · River rise '+fr.river_rise_m+' m · Flood risk '+fr.flood_risk_pct+'%',28,68);
   requestAnimationFrame(frame);
 }
 requestAnimationFrame(frame);
}
var agHistory=[],agSession=[];
function ask(text){
 text=(text||input.value||'').trim();if(!text)return;
 msg(text,'me');input.value='';
 var wait=msg('Understanding, planning and running my tools…','ai');
 window.fetchJsonSafe('/agent/chat',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({message:text,history:agHistory})})
  .then(function(r){wait.textContent=r.answer||'Done.';showOut(r);setChips(r.suggestions);
   agHistory.push({intent:r.intent,data:r.data});agHistory=agHistory.slice(-8);
   agSession.push({q:text,a:r.answer,intent:r.intent,confidence:r.confidence})})
  .catch(function(e){wait.textContent='Something failed: '+window.cleanUploadError(e)+' Please try again.'});
}
document.getElementById('agSend').onclick=function(){ask()};
input.addEventListener('keydown',function(e){if(e.key==='Enter')ask()});

/* Voice input and session report */
(function(){
 var mic=document.getElementById('agMic');
 var SR=window.SpeechRecognition||window.webkitSpeechRecognition;
 if(!SR){mic.disabled=true;mic.title='Voice input is not supported in this browser';mic.textContent='Voice N/A'}
 else mic.onclick=function(){
   var rec=new SR();rec.lang='hi-IN';rec.interimResults=false;
   mic.textContent='Listening…';
   rec.onresult=function(e){var t=e.results[0][0].transcript;input.value=t;mic.textContent='🎙 Voice';ask(t)};
   rec.onerror=function(){mic.textContent='🎙 Voice'};
   rec.onend=function(){if(mic.textContent==='Listening…')mic.textContent='🎙 Voice'};
   rec.start();
 };
 document.getElementById('agReport').onclick=function(){
   var rows=agSession.map(function(x,i){return '<h2>'+(i+1)+'. '+esc(x.q)+'</h2><p>'+esc(x.a)
     +'</p><p>Intent: '+esc(x.intent)+' · Confidence: '+(x.confidence||'-')+'%</p>'}).join('')
     ||'<p>No questions yet. Ask TwinEarth.ai something first.</p>';
   var html='<!DOCTYPE html><html><head><meta charset=utf-8><title>TwinEarth.ai Session Report</title>'
     +'<style>body{font-family:sans-serif;max-width:820px;margin:2rem auto;padding:0 1rem;line-height:1.55}</style><\/head><body>'
     +'<h1>TwinEarth.ai Agentic Session Report</h1><p>Built by TwinEarth.ai. Numbers come from TwinEarth.ai tools. Estimates and scenario limits were shown with each answer.</p>'
     +rows+'<\/body><\/html>';
   var a=document.createElement('a');
   a.href=URL.createObjectURL(new Blob([html],{type:'text/html'}));
   a.download='twinearth-session-report.html';a.click();
 };
})();

/* Import: drag, drop, choose -> real model endpoints */
var drop=document.getElementById('agDrop'),files=document.getElementById('agFiles'),
    impOut=document.getElementById('agImportOut');
['dragover','dragenter'].forEach(function(ev){drop.addEventListener(ev,function(e){e.preventDefault();drop.classList.add('over')})});
['dragleave','drop'].forEach(function(ev){drop.addEventListener(ev,function(e){e.preventDefault();drop.classList.remove('over')})});
drop.addEventListener('drop',function(e){runImport(e.dataTransfer.files)});
files.addEventListener('change',function(){runImport(files.files)});
async function runImport(list){
 if(!list||!list.length)return;
 var chosen=Array.prototype.slice.call(list);
 var before=chosen.reduce(function(a,f){return a+f.size},0);
 impOut.innerHTML='<p class=status><span class=spin></span> Preparing your photo'
  +(chosen.length>1?'s':'')+' ('+Math.round(before/1024)+' KB) — resizing large '
  +'photos automatically, then building your 3D model…</p>';
 try{
  // Resize in the browser first: a raw phone photo can exceed the hosting
  // upload limit and come back as plain text, not JSON. Budget the whole
  // batch so many photos together also stay safely under the limit.
  var n=chosen.length;
  var per=n===1?900000:Math.max(70000,Math.min(350000,Math.floor(3200000/n)));
  var fd=new FormData(),total=0;
  for(var i=0;i<n;i++){
   var small=await window.shrinkPhotoForUpload(chosen[i],per,n===1?1600:1200);
   total+=small.size;fd.append('files',small);}
  if(total>3800000)throw new Error('Those photos are still too large together. '
   +'Please import fewer photos at a time.');
  impOut.innerHTML='<p class=status><span class=spin></span> Photo ready ('
   +Math.round(total/1024)+' KB). Checking quality, choosing configuration, '
   +'building your 3D model…</p>';
  var r=await window.fetchJsonSafe(
   n>1?'/upload/multiview-model':'/upload/model',{method:'POST',body:fd});
  impOut.innerHTML='<h3>Your 3D model is ready</h3><p>'+esc(r.ai_summary||'')
      +'</p><p>Points: '+r.points+(r.views?' · Views fused: '+r.views:'')+'</p>'
      +'<div class=grid><div class=card><h3>Model preview</h3><img src="'+r.preview_url+'"></div>'
      +(r.depth_url?'<div class=card><h3>AI depth</h3><img src="'+r.depth_url+'"></div>':'')+'</div>'
      +'<p><button type=button id=agPly>Download PLY Model</button> '
      +'<a class=dl href="/home/colab/">Full COLMAP + 3DGS in Colab</a></p>'
      +'<p class=status>One photo is a 3D relief preview. True 360 reconstruction needs overlapping photos from all sides through the Colab GPU pipeline.</p>';
  document.getElementById('agPly').onclick=function(){
      var bin=atob(r.ply_gzip_b64),bytes=new Uint8Array(bin.length);
      for(var i=0;i<bin.length;i++)bytes[i]=bin.charCodeAt(i);
      function save(blob,name){var a=document.createElement('a');
        a.href=URL.createObjectURL(blob);a.download=name;a.click()}
      if(window.DecompressionStream){
        new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip')))
          .blob().then(function(b){save(b,'twinearth-model.ply')})
          .catch(function(){save(new Blob([bytes]),'twinearth-model.ply.gz')});
      }else save(new Blob([bytes]),'twinearth-model.ply.gz');
  };
  msg('Your model is ready below the import box. Ask me: light is too much, fix parameters.','ai');
 }catch(e){
  impOut.innerHTML='<p class=status>Import could not finish: '
   +esc(window.cleanUploadError(e))+' Try a clear JPG or PNG photo.</p>';
 }
}

/* Knowledge base */
window.fetchJsonSafe('/agent/knowledge').then(function(r){
 document.getElementById('agKnowledge').innerHTML=r.knowledge_base.map(function(k){
  return '<p><b>'+esc(k.tool)+'</b> — '+esc(k.does)+' <a href="'+k.where+'">Open</a></p>'}).join('');
}).catch(function(){});

/* 12 models: cards + WebGL GLB viewer */
var viewer={gl:null,prog:null,buf:{},count:0,az:-.7,el:.45,dist:3.2,auto:true,name:''};
function initGL(){
 var cv=document.getElementById('agViewer');
 var gl=cv.getContext('webgl2',{alpha:true})||cv.getContext('webgl',{alpha:true});
 if(!gl){document.getElementById('agViewerName').textContent='WebGL is not available in this browser. Download GLB or PLY below.';return}
 if(!window.WebGL2RenderingContext||!(gl instanceof WebGL2RenderingContext)){
   gl.getExtension('OES_element_index_uint');}
 viewer.gl=gl;
 var vs='attribute vec3 p;attribute vec3 n;attribute vec4 c;uniform mat4 m;'
   +'varying vec3 vn;varying vec4 vc;varying vec3 vp;'
   +'void main(){gl_Position=m*vec4(p,1.0);vn=n;vc=c;vp=p;}';
 var fs='precision mediump float;varying vec3 vn;varying vec4 vc;varying vec3 vp;'
   +'void main(){vec3 N=normalize(vn);'
   +'vec3 L=normalize(vec3(-.45,-.55,.85));'
   +'float diff=max(dot(N,L),0.0);'
   +'float hemi=.5+.5*N.z;'
   +'vec3 V=normalize(vec3(0.0,-1.0,.45));'
   +'vec3 H=normalize(L+V);'
   +'float spec=pow(max(dot(N,H),0.0),42.0)*.16;'
   +'vec3 col=vc.rgb*(.34+.3*hemi+.62*diff)+spec;'
   +'float fog=smoothstep(2.6,5.2,length(vp));'
   +'col=mix(col,vec3(.05,.11,.16),fog*.35);'
   +'gl_FragColor=vec4(col,1.0);}';
 function sh(type,src){var s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);return s}
 var pr=gl.createProgram();gl.attachShader(pr,sh(gl.VERTEX_SHADER,vs));
 gl.attachShader(pr,sh(gl.FRAGMENT_SHADER,fs));gl.linkProgram(pr);gl.useProgram(pr);
 viewer.prog=pr;gl.enable(gl.DEPTH_TEST);
 var drag=null;
 cv.addEventListener('pointerdown',function(e){drag=[e.clientX,e.clientY];viewer.auto=false;cv.setPointerCapture(e.pointerId)});
 cv.addEventListener('pointermove',function(e){if(!drag)return;
   viewer.az+=(e.clientX-drag[0])*.01;viewer.el+=(e.clientY-drag[1])*.01;
   viewer.el=Math.max(-1.3,Math.min(1.3,viewer.el));drag=[e.clientX,e.clientY]});
 cv.addEventListener('pointerup',function(){drag=null});
 cv.addEventListener('wheel',function(e){e.preventDefault();
   viewer.dist=Math.max(1.4,Math.min(8,viewer.dist*(e.deltaY>0?1.1:.9)))},{passive:false});
 (function loop(){drawGL();requestAnimationFrame(loop)})();
}
function mat4(){
 var az=viewer.az,el=viewer.el,d=viewer.dist;
 if(viewer.auto)viewer.az+=.006;
 var ca=Math.cos(az),sa=Math.sin(az),ce=Math.cos(el),se=Math.sin(el);
 var eye=[d*ce*sa,-d*ce*ca,d*se],up=[0,0,1];
 var f=[-eye[0],-eye[1],-eye[2]];var fl=Math.hypot(f[0],f[1],f[2]);f=f.map(function(x){return x/fl});
 var r=[f[1]*up[2]-f[2]*up[1],f[2]*up[0]-f[0]*up[2],f[0]*up[1]-f[1]*up[0]];
 var rl=Math.hypot(r[0],r[1],r[2])||1;r=r.map(function(x){return x/rl});
 var u=[r[1]*f[2]-r[2]*f[1],r[2]*f[0]-r[0]*f[2],r[0]*f[1]-r[1]*f[0]];
 var view=[r[0],u[0],-f[0],0,r[1],u[1],-f[1],0,r[2],u[2],-f[2],0,
   -(r[0]*eye[0]+r[1]*eye[1]+r[2]*eye[2]),
   -(u[0]*eye[0]+u[1]*eye[1]+u[2]*eye[2]),
   (f[0]*eye[0]+f[1]*eye[1]+f[2]*eye[2]),1];
 var asp=900/520,fov=1/Math.tan(.42),near=.05,far=50;
 var proj=[fov/asp,0,0,0,0,fov,0,0,0,0,(far+near)/(near-far),-1,0,0,2*far*near/(near-far),0];
 var out=new Array(16).fill(0);
 for(var c=0;c<4;c++)for(var rw=0;rw<4;rw++)for(var k=0;k<4;k++)
   out[c*4+rw]+=proj[k*4+rw]*view[c*4+k];
 return out;
}
function drawGL(){
 var gl=viewer.gl;if(!gl||!viewer.count)return;
 var cv=document.getElementById('agViewer');
 gl.viewport(0,0,cv.width,cv.height);
 gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
 gl.uniformMatrix4fv(gl.getUniformLocation(viewer.prog,'m'),false,mat4());
 [['p',viewer.buf.p,3],['n',viewer.buf.n,3],['c',viewer.buf.c,4]].forEach(function(x){
   var loc=gl.getAttribLocation(viewer.prog,x[0]);
   gl.bindBuffer(gl.ARRAY_BUFFER,x[1]);gl.enableVertexAttribArray(loc);
   gl.vertexAttribPointer(loc,x[2],gl.FLOAT,false,0,0)});
 gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,viewer.buf.i);
 gl.drawElements(gl.TRIANGLES,viewer.count,gl.UNSIGNED_INT,0);
}
function openModel(m){
 document.getElementById('agViewerName').textContent='Loading '+m.name+' …';
 fetch(m.glb).then(function(r){return r.arrayBuffer()}).then(function(buf){
   var dv=new DataView(buf),jsonLen=dv.getUint32(12,true);
   var gltf=JSON.parse(new TextDecoder().decode(new Uint8Array(buf,20,jsonLen)));
   var binOff=20+jsonLen+8;
   function acc(i){var a=gltf.accessors[i],bv=gltf.bufferViews[a.bufferView];
     var off=binOff+(bv.byteOffset||0)+(a.byteOffset||0);
     return {off:off,count:a.count,type:a.type}}
   var pa=acc(0),na=acc(1),ca=acc(2),ia=acc(3);
   var pos=new Float32Array(buf.slice(pa.off,pa.off+pa.count*12));
   var nor,col;
   if(gltf.accessors[1].componentType===5120){
     var n8=new Int8Array(buf.slice(na.off,na.off+na.count*3));
     nor=new Float32Array(n8.length);
     for(var ni=0;ni<n8.length;ni++)nor[ni]=n8[ni]/127;
   }else nor=new Float32Array(buf.slice(na.off,na.off+na.count*12));
   if(gltf.accessors[2].componentType===5121){
     var c8=new Uint8Array(buf.slice(ca.off,ca.off+ca.count*4));
     col=new Float32Array(c8.length);
     for(var ci=0;ci<c8.length;ci++)col[ci]=c8[ci]/255;
   }else col=new Float32Array(buf.slice(ca.off,ca.off+ca.count*16));
   var idx=new Uint32Array(buf.slice(ia.off,ia.off+ia.count*4));
   var mn=[1e9,1e9,1e9],mx=[-1e9,-1e9,-1e9];
   for(var i=0;i<pos.length;i+=3)for(var k=0;k<3;k++){
     mn[k]=Math.min(mn[k],pos[i+k]);mx[k]=Math.max(mx[k],pos[i+k])}
   var cen=mn.map(function(v,k){return (v+mx[k])/2});
   var sc=1.7/(Math.max(mx[0]-mn[0],mx[1]-mn[1],mx[2]-mn[2])||1);
   for(var j=0;j<pos.length;j+=3)for(var q=0;q<3;q++)pos[j+q]=(pos[j+q]-cen[q])*sc;
   if(!viewer.gl)initGL();
   var gl=viewer.gl;if(!gl)return;
   function buffer(data,target){var b=gl.createBuffer();gl.bindBuffer(target,b);
     gl.bufferData(target,data,gl.STATIC_DRAW);return b}
   viewer.buf={p:buffer(pos,gl.ARRAY_BUFFER),n:buffer(nor,gl.ARRAY_BUFFER),
     c:buffer(col,gl.ARRAY_BUFFER),i:buffer(idx,gl.ELEMENT_ARRAY_BUFFER)};
   viewer.count=idx.length;viewer.auto=true;viewer.name=m.name;
   document.getElementById('agViewerName').textContent=
     m.name+' · '+m.vertices+' vertices · '+m.faces+' faces · Drag to rotate, scroll to zoom.';
   document.getElementById('agViewer').scrollIntoView({behavior:'smooth',block:'center'});
 }).catch(function(e){document.getElementById('agViewerName').textContent='Could not load model: '+e});
}
function b64Blob(b64,type){
 var bin=atob(b64),bytes=new Uint8Array(bin.length);
 for(var i=0;i<bin.length;i++)bytes[i]=bin.charCodeAt(i);
 return new Blob([bytes],{type:type});
}
function runLiveBuilder(spec){
 var st=document.getElementById('lbStatus');
 var body=(typeof spec==='string')?{type:spec}:(spec||{});
 if(!body.type){st.textContent='Tap a model above and I build it.';return}
 var label=body.label||(body.type==='field'?'field crop':body.type);
 st.innerHTML='<span class=spin></span> Building exactly what you said: '
   +esc(label)+'. TwinEarth.ai is choosing realistic proportions itself…';
 document.getElementById('liveBuilder').scrollIntoView({behavior:'smooth',block:'center'});
 window.fetchJsonSafe('/agent/build3d',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify(body)})
  .then(function(r){
   st.textContent='Ready. Built from your words: '+(r.label||label)+'. Fresh variation every time.';
   var glbUrl=URL.createObjectURL(b64Blob(r.glb_b64,'model/gltf-binary'));
   var plyUrl=URL.createObjectURL(b64Blob(r.ply_b64,'model/ply'));
   document.getElementById('lbDownloads').innerHTML=
    '<a class=dl href="'+glbUrl+'" download="'+r.filename+'.glb">Download GLB</a> '
    +'<a class=dl href="'+plyUrl+'" download="'+r.filename+'.ply">Download PLY</a> '
    +'<button type=button id=lbAgain>Make Another Variation</button>';
   document.getElementById('lbAgain').onclick=function(){
     var again=Object.assign({},body);delete again.seed;runLiveBuilder(again)};
   document.getElementById('lbResult').innerHTML='<h3>What TwinEarth.ai built</h3>'
    +'<div class=agplan>'+(r.notes||[]).map(function(x){return '<div><b>✓</b> '+esc(x)+'</div>'}).join('')+'</div>'
    +table({model:r.label||label,built_from:r.description||label,
     detail_level:r.detail_level||'advanced',
     size_chosen_by_system:r.input.width_m+' x '+r.input.depth_m+' x '+r.input.height_m+' m',
     floors:r.input.floors||'not applicable',
     vertices:r.vertices,faces:r.faces,generated_live:'yes',pre_made:'no',
     dimensions_asked_from_you:'none'})
    +'<p class=status>'+esc(r.honesty)+'</p>';
   openModel({name:r.label||('Advanced '+label),glb:glbUrl,vertices:r.vertices,faces:r.faces});
  })
  .catch(function(e){st.textContent='Could not generate: '+window.cleanUploadError(e)});
}
document.querySelectorAll('#lbGrid button').forEach(function(b){
 b.onclick=function(){runLiveBuilder(b.getAttribute('data-lbtype'))};
});
window.runLiveBuilder=runLiveBuilder;
})();
</script>
"""
