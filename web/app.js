import * as THREE from './vendor/three.module.min.js';
const $=s=>document.querySelector(s), still=matchMedia('(prefers-reduced-motion: reduce)').matches;
(function graph(){
  const c=$('#graph');let r;try{r=new THREE.WebGLRenderer({canvas:c,antialias:devicePixelRatio<1.5,alpha:true})}catch{return}
  const scene=new THREE.Scene(),cam=new THREE.PerspectiveCamera(50,1,.1,100),g=new THREE.Group();cam.position.z=17;scene.add(g);
  const N=140,pts=Array.from({length:N},(_,i)=>{const y=1-2*(i+.5)/N,a=i*2.39996,q=Math.sqrt(1-y*y);return new THREE.Vector3(Math.cos(a)*q,y,Math.sin(a)*q).multiplyScalar(5+(i%5)*.45)});
  const dot=new THREE.SphereGeometry(.07,10,10),white=new THREE.MeshBasicMaterial({color:0xbfc9ff});
  pts.forEach(p=>{const m=new THREE.Mesh(dot,white);m.position.copy(p);g.add(m)});
  const seg=[];pts.forEach((p,i)=>pts.slice(i+1).forEach(q=>{if(p.distanceTo(q)<2)seg.push(p,q)}));
  g.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(seg),new THREE.LineBasicMaterial({color:0xffffff,transparent:true,opacity:.14})));
  /* the highlighted path: question -> work -> author -> company -> city */
  const hops=[3,38,71,104,133].map(i=>pts[i]),orange=new THREE.MeshBasicMaterial({color:0xff8a3d});
  const marks=hops.map(p=>{const m=new THREE.Mesh(new THREE.SphereGeometry(.22,16,16),orange);m.position.copy(p);g.add(m);return m});
  const curves=hops.slice(1).map((b,i)=>new THREE.QuadraticBezierCurve3(hops[i],hops[i].clone().add(b).multiplyScalar(.8),b));
  const tubes=curves.map(cu=>{const t=new THREE.Mesh(new THREE.TubeGeometry(cu,60,.05,6),orange);g.add(t);return t});
  const probe=new THREE.Mesh(new THREE.SphereGeometry(.16,16,16),new THREE.MeshBasicMaterial({color:0xffffff}));g.add(probe);
  const size=()=>{r.setPixelRatio(Math.min(devicePixelRatio,1.25));r.setSize(c.clientWidth,c.clientHeight,false);cam.aspect=c.clientWidth/c.clientHeight;cam.updateProjectionMatrix();g.position.set(cam.aspect>1?4.5:0,cam.aspect>1?.5:3,0)};
  addEventListener('resize',size);size();
  let mx=0,my=0;addEventListener('pointermove',e=>{mx=e.clientX/innerWidth-.5;my=e.clientY/innerHeight-.5});
  r.setAnimationLoop(ms=>{if(scrollY>innerHeight)return;const t=still?3.99:(ms/900)%5,h=Math.min(3,Math.floor(t)),f=Math.min(1,t-h);
    tubes.forEach((tu,i)=>{tu.geometry.setDrawRange(0,Math.floor((i<h?1:i===h?f:0)*60)*36)});
    probe.position.copy(curves[h].getPoint(f));marks.forEach((m,i)=>m.scale.setScalar(i<=t?1.2:.6));
    g.rotation.y=(still?0:ms/9000)+mx*.6;g.rotation.x=my*.4;r.render(scene,cam)});
})();
const runs={bad:[['Searched “Aether Dynamics company”, a name the question never mentioned',1],['Searched “Aether Dynamics headquarters”',1],['Searched “Aether Dynamics location”',1],['Answered “not available”',1]],
good:[['Search the work, Cinder and Ash, to find its author'],['Search the author to find their employer'],['Search the company to find its headquarters city'],['Search the city to find the year it was founded'],['Answer with that year']]};
function show(k){$('#trace').replaceChildren(...runs[k].map(([t,x],i)=>{const li=document.createElement('li');li.textContent=t;li.style.animationDelay=i*.18+'s';if(x)li.className='x';return li}));for(const id of ['bad','good'])$('#'+id).setAttribute('aria-pressed',id===k)}
$('#bad').onclick=()=>show('bad');$('#good').onclick=()=>show('good');show('bad');
new IntersectionObserver(([e],o)=>{if(!e.isIntersecting)return;o.disconnect();document.querySelectorAll('#fam li').forEach(li=>li.querySelector('i').style.transform=`scaleX(${li.dataset.v/100})`);
const el=$('.score strong'),s=performance.now();(function f(n){const p=Math.min(1,(n-s)/1100);el.textContent=Math.round(69*p);if(p<1)requestAnimationFrame(f)})(s)},{threshold:.2}).observe($('#fam'));
