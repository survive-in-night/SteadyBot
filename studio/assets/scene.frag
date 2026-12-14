#version 330
in vec3 p,n,albedo;
out vec4 outColor;
uniform vec3 eye,center;
uniform vec2 wheelA,wheelB,command;
uniform int kind;
uniform bool terrain;

float band(float x,float width){
    float aa=max(fwidth(x)*.65,.0001);
    return 1.-smoothstep(width-aa,width+aa,abs(x));
}
float seam(float x){return abs(fract(x+.5)-.5);}
float spot(vec2 v){return exp(-dot(v,v));}
void main(){
    vec3 N=normalize(n);
    vec3 L=normalize(vec3(-.72,-.44,1));
    vec3 V=normalize(eye-p);
    float d=distance(eye,p);
    vec3 c=albedo;
    if(kind==1 || kind==3){
        vec2 q=p.xy;
        float grid=min(seam(q.x),seam(q.y));
        float sun=smoothstep(-.35,.35,sin(q.x*1.72+q.y*1.1)+.26);
        c=mix(vec3(.755,.797,.81),vec3(.956,.925,.86),sun);
        if(terrain)c=vec3(.852,.829,.785)*(.75+.34*max(0.,dot(N,L)));
        c-=.088*band(grid,.0025)*exp(-.04*d);
        if(!terrain){
            float line=abs(seam(q.y/8.-.5)*8.-.046);
            c=mix(c,vec3(.89,.65,.31),band(line,.012));
            c-=.32*band(q.x*5.-floor(q.x*5.+.5),.024)*band(seam(q.y/8.-.5)*8.-.16,.045);
        }
        vec2 off=q-center.xy;
        c*=1.-.28*spot((off-vec2(.13,.08))/vec2(.235,.18))-.14*spot(off/.18);
        c*=1.-.58*spot((q-wheelA)/.062)-.58*spot((q-wheelB)/.062);
        if(kind==3)c=albedo;
        float len=length(command);
        if(len>.005){
            vec2 u=command/len;
            vec2 z=vec2(dot(off,u)-.174,abs(dot(off,vec2(-u.y,u.x))));
            float arrow=.335*len;
            float head=min(.09,arrow*.38);
            float shaft=max(max(-z.x,z.x-arrow+head-.002),z.y-.013);
            float tip=max(arrow-head-z.x,z.y-.54*(arrow-z.x));
            float sd=min(shaft,tip);
            float aa=max(.0001,fwidth(sd));
            c=mix(c,vec3(.864,.133,.09),1.-smoothstep(-aa*.5,aa*.5,sd));
        }
    }else if(kind==2){
        float window=step(1.05,p.z)*step(p.z,3.8)*step(.065,seam((p.x+p.y)/1.8))*step(.02,seam(p.z/1.26));
        c=mix(vec3(.82,.84,.83),vec3(1.,.992,.945),window);
        if(p.z<.34)c=vec3(.34,.50,.53);
    }else if(kind==0){
        float diffuse=.57+.28*N.z+.36*max(0.,dot(L,N));
        c=c*diffuse+vec3(.035,.05,.066)+.22*pow(max(dot(N,normalize(L+V)),0.),38.);
    }
    outColor=vec4(mix(c,vec3(.92,.925,.91),smoothstep(5.,33.,d)),1);
}
