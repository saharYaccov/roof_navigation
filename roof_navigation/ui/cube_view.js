// One animation per recorded world transformation. Acknowledge after the final painted frame.
let activeCanvas, activeFrame;
function mountCube() {
    const host = element.querySelector(".cube-frame");
    const canvas = host?.querySelector("canvas");
    if (!canvas || (canvas === activeCanvas && activeFrame === host.dataset.frame)) return;
    const snapshot = activeFrame = host.dataset.frame;
    activeCanvas = canvas;
    const data = JSON.parse(host.dataset.frame);
    const ctx = canvas.getContext("2d");
    const started = performance.now();
    const swapped = new Set(data.swaps.map(([r,c]) => (r-1)*8+c-1));
    const [right,left] = data.turn;
    const visitCounts = new Map(data.visits.map(([z,r,c,count])=>[z*64+r*8+c,count]));
    const az = (data.azimuth+16)*Math.PI/180;
    const elevation = Math.max(.12, Math.abs(Math.sin(data.elevation*Math.PI/180)));
    const scale=32, height=145;
    function turnPoint(x,y,angle) {
        const dx=x-4, dy=y-4;
        return [4+dx*Math.cos(angle)-dy*Math.sin(angle),4+dx*Math.sin(angle)+dy*Math.cos(angle)];
    }
    function project(x,y,z) {
        return [302+scale*((x-4)*Math.cos(az)-(y-4)*Math.sin(az)),
                526+scale*elevation*((x-4)*Math.sin(az)+(y-4)*Math.cos(az))-z*height];
    }
    function path(points,fill,stroke,width=1) {
        ctx.beginPath();
        points.forEach(([x,y],i)=>i ? ctx.lineTo(x,y) : ctx.moveTo(x,y));
        ctx.closePath();
        if(fill){ctx.fillStyle=fill;ctx.fill();}
        if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=width;ctx.stroke();}
    }
    function text(str,x,y,size,color="#174235",bold=false) {
        ctx.fillStyle=color;ctx.font=(bold?"bold ":"")+size+"px system-ui";ctx.fillText(str,x,y);
    }
    function agent(x,y) {
        ctx.beginPath();ctx.arc(x,y,8,0,Math.PI*2);ctx.fillStyle="#ffdf12";ctx.fill();
        ctx.strokeStyle="#523b05";ctx.lineWidth=2.2;ctx.stroke();
    }
    function flag(x,y) {
        ctx.strokeStyle="#121b17";ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x,y-23);ctx.stroke();
        path([[x,y-23],[x+17,y-17],[x,y-12]],"#16ff18","#121b17",1.6);
    }
    function render(now) {
        if(!canvas.isConnected || activeCanvas!==canvas || activeFrame!==snapshot) return;
        const t=data.duration ? Math.min(1,(now-started)/(1000*data.duration)) : 1;
        const quarters=t*(right+left);
        const angle=(quarters<=right?quarters:2*right-quarters)*Math.PI/2;
        const movingZ=(z,r,c)=>z<2 && swapped.has(r*8+c) ? z+(1-2*z)*t : z;
        function position(z,r,c,fixture=false) {
            const [x,y] = z===0 ? turnPoint(c+.5,r+.5,angle):[c+.5,r+.5];
            return [x,y,fixture?z:movingZ(z,r,c)];
        }
        ctx.fillStyle="#f3f6f4";ctx.fillRect(0,0,960,700);
        text("Gods’ Cube",28,48,30,"#163e32",true);
        text("Stage 5 · 3 layers · 8 × 8",29,77,17);
        const ordered = data.tiles.map(([z,r,c,color])=>({z,r,c,color,h:movingZ(z,r,c)})).sort((a,b)=>a.h-b.h);
        const insetLayer=t<1?data.agent[0]:data.final[0];
        const inset=(x,y)=>[610+x*37,213+y*37];
        text("Layer "+(insetLayer+1)+"  ·  top view",610,179,20,"#163e32",true);
        for(const {z,r,c,color,h} of ordered) {
            const corners=[[c,r],[c+1,r],[c+1,r+1],[c,r+1]].map(([x,y])=>z===0?turnPoint(x,y,angle):[x,y]);
            path(corners.map(([x,y])=>project(x,y,h)),color,"#789183",.75);
            if(Math.round(h)===insetLayer) path(corners.map(([x,y])=>inset(x,y)),color,"#74897d",1);
        }
        for(let z=0;z<3;z++) {
            const corners=[[0,0],[8,0],[8,8],[0,8]].map(([x,y])=>z===0?turnPoint(x,y,angle):[x,y]);
            path(corners.map(([x,y])=>project(x,y,z)),null,["#174d38","#298b64","#70a736"][z],2.5);
            text("L"+(z+1),43,525-z*height,17,"#246a4c",true);
        }
        for(const [lower,upper] of data.pads) {
            const [z,r,c]=lower;
            const [x,y]=position(z,r,c,true);
            const ends=[project(x,y,z),project(x,y,upper[0])];
            ctx.strokeStyle="#c54236";ctx.lineWidth=3;ctx.beginPath();
            ctx.moveTo(...ends[0]);ctx.lineTo(...ends[1]);ctx.stroke();
            for(const [i,p] of ends.entries()) {
                const mark=(xx,yy)=>path([[xx,yy+(i?5:-5)],[xx-5,yy+(i?-4:4)],[xx+5,yy+(i?-4:4)]],"#e54b37","#782b25");
                mark(...p); if(z+i===insetLayer) mark(...inset(x,y));
            }
        }
        const [gz,gr,gc]=data.goal;
        flag(...project(gc+.5,gr+.5,gz));
        if(insetLayer===gz) flag(...inset(gc+.5,gr+.5));
        for(const [key,n] of visitCounts) {
            if(Math.floor(key/64)!==insetLayer) continue;
            const [x,y]=inset(key%8+.5,Math.floor(key%64/8)+.5);
            ctx.fillStyle="#37795c";ctx.beginPath();ctx.arc(x+9,y+9,Math.min(4,1+Math.log2(n+1)),0,Math.PI*2);ctx.fill();
        }
        const [x,y,z]=position(...data.agent);
        agent(...project(x,y,z)); if(Math.round(z)===insetLayer) agent(...inset(x,y));
        text("sonexaII  ·  step "+data.step,610,552,18,"#174235",true);
        if(right || swapped.size) text(right?"Layer 1 · "+right+" right / "+left+" left":"Layer 2 · "+swapped.size+" tile pairs",610,586,16);
        if(t<1) requestAnimationFrame(render);
        else if(data.token) requestAnimationFrame(()=>{if(canvas.isConnected && canvas===activeCanvas && activeFrame===snapshot) trigger("click",{token:data.token});});
    }
    requestAnimationFrame(render);
}
new MutationObserver(mountCube).observe(element,{childList:true,subtree:true,attributes:true,attributeFilter:["data-frame"]});
mountCube();
