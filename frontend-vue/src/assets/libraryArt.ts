import type { ObjectDirective } from 'vue';
import { drawTidePlate } from './tidePlate';

export const prints = ['海上航行', '暮色风帆', '松林湖畔', '书院拱廊'];

export function jacketId(documentId: string) {
  let hash = 0;
  for (const char of documentId) hash = Math.imul(hash, 31) + char.charCodeAt(0);
  return (hash >>> 0) % prints.length;
}

// Only cache the seven public templates, never documents or their identifiers.
type Art = number | 'wave' | 'atlas' | 'pine';
const surfaces = new Map<Art, HTMLCanvasElement>();

function paint(canvas: HTMLCanvasElement, art: Art) {
  const target = canvas.getContext('2d');
  if (!target) return;
  let surface = surfaces.get(art);
  if (!surface) {
    surface = document.createElement('canvas');
    surface.width = canvas.width;
    surface.height = canvas.height;
    if (!surface.getContext('2d')) return;
    if (typeof art === 'number') landscape(surface, art);
    else if (art === 'wave') wave(surface);
    else drawTidePlate(surface, art);
    surfaces.set(art, surface);
  }
  target.drawImage(surface, 0, 0);
}

export const vPrint: ObjectDirective<HTMLCanvasElement, Art> = {
  mounted(canvas, { value }) { paint(canvas, value); },
  updated(canvas, { value, oldValue }) { if (value !== oldValue) paint(canvas, value); },
};

// V1 woodcuts from docs/prototypes/DeepBlue-Brain-library-v1.html. Keep seeds and drawing order stable.
function block(canvas: HTMLCanvasElement, seed: number){
 const g=canvas.getContext('2d')!;
 const rnd=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
 const fill=(p: string, c: string)=>{g.fillStyle=c;g.fill(new Path2D(p))};
 const line=(p: string, c: string, w=1)=>{g.lineWidth=w;g.strokeStyle=c;g.stroke(new Path2D(p))};
 const rect=(x: number, y: number, w: number, h: number, c: string | CanvasGradient)=>{g.fillStyle=c;g.fillRect(x,y,w,h)};
 const disc=(x: number, y: number, r: number, c: string)=>{g.fillStyle=c;g.beginPath();g.arc(x,y,r,0,2*Math.PI);g.fill()};
 const grain=()=>{
  const img=g.getImageData(0,0,canvas.width,canvas.height),buf=img.data;
  for(let i=0;i<buf.length;i+=4){if(!buf[i+3])continue;const d=(rnd()-.5)*30;for(let k=0;k<3;k++)buf[i+k]+=d}
  g.putImageData(img,0,0);
 };
 return {g,rnd,fill,line,rect,disc,grain};
}
function wave(canvas: HTMLCanvasElement){
 const {rnd,fill,line,disc,grain}=block(canvas,128);
 const [deep,light]=['#205281','#52a7bd'];
  fill('M3 113C92 116 83 12 162 17Q203 17 221 62Q189 38 183 70Q175 105 246 116Q211 142 156 131Q83 121 3 113Z',light);
  fill('M19 121C87 107 96 15 174 22Q119 36 132 99Q160 130 245 115Q209 147 144 136Z',deep);
  line('M36 115C127 104 83 24 176 20Q209 19 215 51',deep,6);
  for(let j=0;j<9;j++)line('M'+(25+j*11)+' '+(114+j*2)+'Q'+(88+j*5)+' '+(105+j*6)+' '+(126+j*4)+' '+(44+j*9),j%2?'#fff8dc':light,2.6);
  for(let n=0;n<36;n++)disc(133+rnd()*100,7+rnd()*47,rnd()*5,n%2?deep:'#fffcf4');
 grain();
}
// A fourth plate for lecture notes and papers, with a clear sky above the title line.
function loggia(canvas: HTMLCanvasElement){
 const {g,rnd,fill,line,rect,disc,grain}=block(canvas,1608);
 const paper='#fff0cf',brick='#b85437',light='#f1b46e',shadow='#8b4840',ink='#173c45',pine='#35665a';
 rect(0,0,900,380,'#f8e3bb');
 // Reserve the upper third for long book titles, including at phone widths.
 g.save();g.translate(0,80);g.scale(1,300/380);
 for(let i=0;i<105;i++)rect(rnd()*900,102+rnd()*96,4+rnd()**2*166,1+rnd()*4,paper);
 for(let i=0;i<3;i++){
  let path='M0 310';
  for(let x=0;x<908;x+=3)path+='L'+x+' '+(189+i*32+Math.sin(x*.019+i*3)*16+Math.sin(x*.051+i*.6)*6+rnd()*6);
  fill(path+'V320H0Z',['#e4a279','#ad7459',pine][i]);
 }
 for(let x=0;x<415;x+=17+rnd()*30){
  const y=212+21*Math.sin(x/38)+16*rnd(),w=24+23*rnd();
  rect(x,y,w,52,paper);rect(x+w*.55,y,w*.45,52,shadow);
  fill('M'+(x-3)+' '+y+'l14 -10h'+(w-16)+'l8 10z',brick);
  rect(x+6,y+4,4,11,ink);
 }
 // The ribbed dome and the low arcade share a single dark underprint.
 rect(477,154,167,96,paper);rect(594,154,50,95,light);
 rect(549,77,24,25,paper);rect(556,77,7,21,ink);rect(560,51,2,24,ink);
 fill('M545 77L561 62L577 77Z',ink);
 fill('M472 162Q480 115 547 94H576Q633 115 648 162Z',brick);
 fill('M617 162Q614 119 571 94Q633 114 648 162Z',shadow);
 for(let i=-3;i<=3;i++)line('M'+(561+i*4)+' 95Q'+(561+i*20)+' 114 '+(561+i*26)+' 162',paper,3);
 rect(468,162,186,6,ink);rect(474,168,173,5,light);
 for(let i=0;i<7;i++){
  const x=493+i*22;rect(x,182,9,23,shadow);disc(x+4.5,183,4.5,shadow);
 }
 rect(305,221,595,105,ink);rect(304,215,596,13,light);
 fill('M283 218L341 202H902V218Z',brick);
 for(let i=0;i<10;i++){
  const x=311+i*62;
  rect(x+3,235,7,90,shadow);rect(x,235,5,89,paper);
  fill('M'+x+' 226h62v39q-30 -55 -57 0h-5Z',paper);
  rect(x-3,256,14,4,light);rect(x-3,314,14,5,light);
 }
 for(let i=0;i<6;i++)rect(268-i*22,321+i*11,750,11,i%2?shadow:light);
 for(const [x,h] of [[36,151],[96,105],[211,118],[251,76],[711,122],[810,199],[853,246],[894,177]]){
  const y=315+38*rnd();
  rect(x-3,y-h,6,h+17,ink);
  for(let j=0;j<680;j++){
   const t=rnd(),u=(rnd()-.5)*h*.22*Math.sin(Math.PI*t**1.6)**.49;
   disc(x+u,y-h*t,2+rnd()*5,u<-5&&rnd()>.22?pine:ink);
  }
 }
 for(let i=0;i<1250;i++){
  const x=rnd()*940,y=279+59*Math.sin(x/260)+rnd()*97;
  if(x<385||x>763)disc(x,y,2+rnd()*11,i%4?ink:pine);
 }
 for(let i=0;i<840;i++){
  const x=rnd()*900,y=238+rnd()*141;
  rect(x,y,1+15*rnd()**3,.4+rnd()*1.8,i%3?light+'6e':paper+'82');
 }
 g.restore();grain();
}
function landscape(canvas: HTMLCanvasElement, id: number){
 if(id===3)return loggia(canvas);
 const g=canvas.getContext('2d')!;let seed=37+id*59;
 const random=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
 const stamp=(p: string, c: string)=>{g.fillStyle=c;g.fill(new Path2D(p))};
 const stroke=(p: string, c: string, w=1)=>{g.lineWidth=w;g.strokeStyle=c;g.stroke(new Path2D(p))};
 const rect=(x: number, y: number, w: number, h: number, c: string | CanvasGradient)=>{g.fillStyle=c;g.fillRect(x,y,w,h)};
 const ink=[['#c7e6f0','#7aafc6','#4587a5','#265587','#143664','#2b9da7','#fb642b'],['#f9dbad','#da9262','#b75f46','#854846','#422f4a','#b76042','#fc6423'],['#bce8d5','#74ba9d','#368576','#225760','#073942','#479878','#f28832']];
 const [sky,far,rock,coast,deep,sea,rust]=ink[id%3];
 const cream='#fff8de';
 let skyInk=g.createLinearGradient(0,0,0,230);skyInk.addColorStop(0,sky);skyInk.addColorStop(1,cream);rect(0,0,900,380,skyInk);
 // Small bands of cloud, sketched ridgelines and reflected light.
 for(let n=0;n<85;n++){
  const x=random()*880,y=120+Math.sin(x*.008)*31-37*random();
  rect(x,y,10+random()*122,1+random()**4*8,'#fffdf1a1');
 }
 function ridge(x1: number, x2: number, fn: (x: number) => number, col: string, wobble: number){
  g.beginPath();g.moveTo(x1,250);let offset=0;
  for(let x=x1;x<=x2;x+=2){offset=offset*.85+(random()-.5)*wobble;g.lineTo(x,fn(x)+offset)}
  g.lineTo(x2,255);g.closePath();g.fillStyle=col;g.fill();
 }
 ridge(0,900,x=>193-41*Math.cos(x/91+id)-18*Math.sin(x/41+2)-9*Math.sin(x/18),far,5);
 ridge(405,900,x=>196-.13*(x-530)+26*Math.sin(x*.019+id)+10*Math.sin(x*.04),rock,6);
 ridge(600,900,x=>239-(x-610)*.44+17*Math.cos(x*.039),coast,4);
 ridge(0,335,x=>156+x*.26+14*Math.sin(x/30),coast,5);
 for(let i=0;i<290;i++){
  let x=790+random()*110,y=146+random()*82;
  if(y>246-(x-610)*.44+17*Math.cos(x*.039))stroke('M'+x+' '+y+'l-9 13',deep+'88',1.3);
 }
 rect(0,228,900,152,sea);
 for(let n=0;n<690;n++){
  const x=random()*900,y=228+random()**1.7*152;
  rect(x,y,2+random()**3*77,random()*3+.35,[cream+'bb',deep+'80','#fff7e655',sky+'95'][n%4]);
 }
 function boat(x: number, y: number, scale: number){
  g.save();g.translate(x,y);g.scale(scale,scale);
  stamp('M-124 -16L-40 -13L-16 -31H118L91 1H-106Z',deep);
  stamp('M-123 -17L-34 -17L-11 -34H119L110 -19L61 -10H-109Z',rust);
  stamp('M-61 -18V-44H-33V-64H20L30 -46H55V-34H-11L-32 -18Z',cream);
  rect(-39,-67,62,4,deep);rect(-10,-89,3,23,deep);rect(-21,-81,25,3,deep);rect(-1,-51,10,5,rock);
  rect(-54,-61,11,17,rust);rect(-54,-64,11,4,deep);
  for(let i=0;i<5;i++)rect(-29+i*10,-60,7,7,deep);
  for(let i=0;i<6;i++)rect(-52+i*10,-40,6,6,coast);
  stroke('M-106 -17L-104 -59H-96L-74 -19M-102 -58L-117 -26M-103 -48L-79 -31M15 -65L75 -34M84 -35L84 -48',deep,2);
  stamp('M-9 -89l25 4 -25 4Z',rust);rect(25,-20,57,2,cream);
  for(let i=0;i<50;i++)rect(90-random()*310,random()*12,random()*54,2,cream+'de');
  g.restore();
 }
 if(id===1){
  stamp('M603 256L731 255L708 271H619Z',deep);
  rect(677,128,3,128,deep);
  stamp('M671 134L607 242L671 248Z',cream);stamp('M686 161Q726 193 726 245H685Z',rust);
  stroke('M615 239L666 156V243Z',far,2);
  for(let n=0;n<43;n++)rect(594+random()*125,272+random()*12,2+random()*61,1.6,cream+'c8');
 }else if(id===2){
  for(let i=0;i<34;i++){
   const x=690+random()*220,y=250-(x-675)*.18,h=50+random()*85;
   for(let z=1;z<10;z++){
    const r=z/10,w=h*r*.23;
    stamp('M'+x+' '+(y-h*(1-r)-35)+'l'+w+' 38l-'+(w*2)+' 2Z',i%3?deep:coast);
   }
  }
  boat(532,270,.7);
 }else boat(625,269,1);
 for(let layer=0;layer<4;layer++){
  const y0=287+layer*31,phase=layer*3.7;
  const wave=(x: number)=>y0+16*Math.cos(phase+x*.011)+8*Math.cos(x*.019+phase)+2*Math.sin(x*.042)-.0013*Math.max(0,266-x)**2;
  let p='M0 '+wave(0);for(let x=0;x<=902;x+=2)p+='L'+x+' '+(wave(x)+random()*3);
  stamp(p+'L904 381H0Z',[rock,sea,coast,deep][layer]);stroke(p,layer%2?sky:cream,2.1);
  for(let k=0;k<420;k++){
   const x=random()*900,y=wave(x)+random()**1.8*32,w=random()**2*30;
   stroke('M'+x+' '+y+'l'+w+' '+(wave(x+w)-wave(x)),k%2?deep+'7a':cream+'98',1.3);
  }
 }
 const pixels=g.getImageData(0,0,900,380),data=pixels.data;
 for(let k=0;k<data.length;k+=4){const noise=(random()-.5)*22;for(let n=0;n<3;n++)data[k+n]+=noise}
 g.putImageData(pixels,0,0);
}
