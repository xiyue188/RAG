// Original frontispieces from DeepBlue-Brain-login-v1.html. The seed and draw order
// fix the grain, contours and transparent edges of both prints.
export function drawTidePlate(canvas: HTMLCanvasElement, theme: 'atlas' | 'pine') {
  const g = canvas.getContext('2d');
  if (!g) return false;
  g.clearRect(0, 0, canvas.width, canvas.height);
  let seed = 74;
  const rnd=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
  const fill=(p: string, c: string)=>{g.fillStyle=c;g.fill(new Path2D(p))};
  const line=(p: string, c: string, w = 1)=>{g.lineWidth=w;g.strokeStyle=c;g.stroke(new Path2D(p))};
  const rect=(x: number, y: number, w: number, h: number, c: string)=>{g.fillStyle=c;g.fillRect(x,y,w,h)};
  const disc=(x: number, y: number, r: number, c: string)=>{g.fillStyle=c;g.beginPath();g.arc(x,y,r,0,2*Math.PI);g.fill()};
  const grain=()=>{
    const img=g.getImageData(0,0,canvas.width,canvas.height),buf=img.data;
    for(let i=0;i<buf.length;i+=4){if(!buf[i+3])continue;const d=(rnd()-.5)*30;for(let k=0;k<3;k++)buf[i+k]+=d}
    g.putImageData(img,0,0);
  };
  const [mist,shore,sea,rock,ink,accent]=({
    atlas:['#b3d4de','#77a9c1','#4096a6','#2b6081','#193d60','#e76537'],
    pine:['#bacfbe','#7ca68d','#669e91','#33695d','#133f3d','#c27930'],
  })[theme];
  const paper='#fffbea',forest=theme==='pine';
  function pine(x: number, y: number, h: number, c: string){
    rect(x-.012*h,y-h,.024*h,h,c);
    for(let n=0;n<17;n++){
      const r=(n+1)/18,base=y-h+r*h*.89;
      for(let sign of [-1,1]){
        const w=sign*h*r*(.115+rnd()*.095);
        fill('M'+x+' '+(base-.07*h)+'l'+w+' '+(.18*h)+'l'+(-w*.46)+' '+(-.05*h)+'l'+(w*.12)+' '+(.04*h)+'L'+x+' '+base+'Z',c);
      }
    }
  }
  const landmark = (edge: (x: number) => number) => {
    if(forest){
      for(let x=0;x<241;x+=17)pine(x,edge(x)+12,Math.min(edge(x)-8,42+rnd()*144),rnd()>.45?ink:rock);
      fill('M152 225V187L189 160L264 167L292 194V239Z',paper);
      fill('M218 190H292V243L219 235Z',rock);
      fill('M140 191L187 151H264L302 193H219L186 164L153 191Z',accent);
      rect(245,139,12,22,ink);rect(185,197,15,31,ink);
      for(let i=0;i<3;i++)rect(231+19*i,201,10,15,paper);
      for(let x=302;x<405;x+=19)pine(x,edge(x)+33,43+rnd()*76,ink);
    }else{
      fill('M111 225V172H188L219 190V230Z',paper);
      fill('M94 176L121 151H175L194 176Z',accent);
      rect(136,186,12,22,ink);rect(119,183,8,12,rock);
      fill('M164 226L182 92H218L239 242L206 232Z',paper);
      fill('M205 95H218L239 242L211 232Z',mist);
      fill('M178 122H223L228 155H173Z',accent);
      fill('M171 179H230L236 209H166Z',accent);
      for(let y of [108,162,213])rect(191,y,7,11,ink);
      fill('M169 86H231L220 98H180Z',ink);rect(182,55,36,30,ink);rect(188,59,23,18,'#ffca63');rect(196,56,4,24,ink);
      fill('M174 55L200 35L226 55Z',accent);rect(199,22,3,16,ink);disc(200,21,4,ink);
      for(let x=169;x<=234;x+=10)rect(x,74,2,12,ink);rect(169,73,63,2,ink);
      for(let k=0;k<56;k++)rect(203+rnd()*14,100+rnd()*115,6+rnd()*10,1,rock+'55');
    }
    if(!forest){
      for(let [x,y,k] of [[334,68,1],[376,51,.72],[404,78,.5]]){
        g.save();g.translate(x,y);g.scale(k,k);fill('M0 3Q9 -1 19 5Q25 -5 43 -6Q26 -1 20 10Q10 4 0 3Z',ink);g.restore();
      }
    }
  };
  // End the ridges in the water and break the shoreline into progressively shorter strokes.
  const gold='#c69851',sky='#f0c77f';
  disc(693,135,69,sky);
  for(let i=0;i<50;i++){
    const x=130+rnd()*711,y=89+Math.sin(x/90)*21+rnd()*85;
    rect(x,y,7+138*rnd()**2,.7+rnd()*2,i%2?gold+'68':paper+'c4');
  }
  for(let i=0;i<57;i++){
    const x=626+rnd()*130,y=74+rnd()*98;
    rect(x,y,3+rnd()*25,1.4,i%3?paper+'a6':gold+'90');
  }
  function ridge(points: number[][], color: string, rough: number){
    let path='M'+points[0].join(' '),wobble=0;
    for(let i=1;i<points.length;i++){
      const [a,b]=points[i-1],[u,v]=points[i];
      for(let x=a;x<u;x+=1.25){
        wobble=wobble*.8+(rnd()-.5)*rough;
        path+='L'+x+' '+(b+(v-b)*(x-a)/(u-a)+wobble);
      }
    }
    fill(path+'Z',color);
  }
  ridge([[112,241],[207,193],[294,217],[424,151],[467,166],[520,133],[567,166],[581,154],[690,208],[748,173],[796,198],[858,168],[966,241]],mist,5);
  ridge([[144,242],[215,221],[260,192],[296,201],[353,174],[455,220],[499,196],[556,221],[624,172],[663,192],[773,119],[803,149],[832,146],[922,215],[986,242]],shore,4);
  fill('M707 166L773 119L797 145L774 133L771 146L761 139L747 157L748 148Z',paper+'da');
  ridge([[502,247],[607,211],[710,224],[845,175],[887,189],[963,232],[1028,246]],rock,4);
  for(let x=723;x<953;x+=4){
    const w=1-Math.abs(842-x)/125;
    pine(x,238-42*w,(forest?22:7)+rnd()*(forest?98:28)*w,rock);
  }
  for(let i=0;i<490;i++){
    const x=637+rnd()*301,y=203+rnd()*41;
    if(y>268-(x-526)*.22+Math.sin(x*.027)*14)line('M'+x+' '+y+'l-10 6',i%4?shore+'ad':mist,1.15);
  }
  // The unprinted paper shows between long crests, with no straight lower frame.
  fill('M90 247Q502 235 1020 246C859 264 930 290 760 291L660 321L464 340L253 285Z',sea);
  for(let n=0;n<1210;n++){
    const t=rnd(),x=220+t*330+rnd()*(785-625*t),y=243+t*71+Math.sin(x*.015+t)*9*t;
    rect(x,y,1+rnd()**2*49,.8+rnd()*2.9,[sea,ink+'94',paper,shore,rock+'ae'][n%5]);
  }
  for(let n=0;n<110;n++)rect(694+(rnd()-.5)*(60+n*.9),243+rnd()*58,1+rnd()**2*26,1+rnd()*2, n%3?paper:sky);
  for(let j=0;j<4;j++){
    const start=145+69*j,end=945-74*j;
    const tide=(x: number)=>283+j*21+Math.sin(x*.014+2*j)*9+Math.sin(x*.029-j*.24)*4-.00045*(x-567)**2;
    let p='M'+start+' '+tide(start);
    for(let x=start;x<=end;x+=2)p+='L'+x+' '+(tide(x)+rnd()*3);
    for(let x=end;x>=start;x-=2)p+='L'+x+' '+(tide(x)+(28-5*j)*Math.sin(Math.PI*(x-start)/(end-start))**.75+rnd()*3);
    fill(p+'Z',[rock,sea,ink,rock][j]);
    for(let n=0;n<252;n++){
      const x=start-38+rnd()*(end-start+57),w=3+rnd()**2*53,y=tide(x)+rnd()**1.5*30;
      line('M'+x+' '+y+'l'+w+' '+(tide(x+w)-tide(x)),[paper,sea,rock+'ba',ink+'94'][n%4],1+rnd()*2);
    }
  }
  for(let i=0;i<95;i++){
    const x=287+rnd()*462,y=349+36*Math.sin((x-257)/162)*rnd();
    rect(x,y,2+rnd()**2*76,.55+rnd()*1.7,i%4?rock+'ac':gold);
  }
  // The sail sits against the darker shore, away from the title and the building.
  fill('M765 259H824L813 268H776Z',ink);rect(797,188,2,71,ink);
  fill('M794 191L759 250L794 254Z',paper);fill('M803 204Q819 224 822 254H803Z',accent);
  line('M789 208L773 245H790',gold,1.8);
  for(let i=0;i<14;i++)rect(763+rnd()*57,269+rnd()*14,3+rnd()*19,1.6,i%2?paper:ink);
  const cliff='M61 292L125 270L185 227L225 211L270 219L348 232L407 229L454 251L479 278L535 287L553 314L631 350L479 343L435 357L269 320L163 319L199 304Z';
  fill(cliff,ink);
  g.save();g.clip(new Path2D(cliff));
  for(let i=0;i<1780;i++){
    const x=53+rnd()*583,y=202+rnd()*160,w=1+rnd()**2*54;
    line('M'+x+' '+y+'l-'+w+' '+(w*(.64+.32*Math.sin(x*.03))),i%12?rock:paper,rnd()*3+.8);
  }
  g.restore();
  for(let i=0;i<225;i++){
    const x=54+rnd()*392,y=275+(x-48)*.16+rnd()**2*25;
    rect(x,y,rnd()**2*97+1,.8+rnd()*2.8,i%4?ink:paper);
  }
  for(let x=160;x<294;x+=8)pine(x,256-.14*(x-175),20+rnd()*(forest?110:35),ink);
  g.save();g.translate(143,4);landmark(x=>228+Math.abs(x-151)*.31);g.restore();
  grain();
  return true;
}
