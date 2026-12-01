// Frame-synchronous WebGL2 counterpart of iamccs_postcorrect_core.correct_rgb.
const vertex = `#version 300 es
void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(p*2.-1.,0.,1.);}`;
const shared = `#version 300 es
precision highp float;
uniform sampler2D sourceImage;
uniform ivec2 size;
out vec4 outColor;
int reflectIndex(int n,int length){if(length==1)return 0;int p=2*(length-1);int k=abs(n)%p;return k<length?k:p-k;}
vec4 pixel(ivec2 p){return texelFetch(sourceImage,ivec2(reflectIndex(p.x,size.x),reflectIndex(p.y,size.y)),0);}
const vec3 luma=vec3(.2126,.7152,.0722);
`;
const blur = shared + `
uniform float sigma;
uniform bool vertical;
void main(){
 ivec2 p=ivec2(gl_FragCoord.xy);vec2 sum=vec2(0.),weight=vec2(0.);
 int radius=int(round(4.*sigma*5.));int fineRadius=int(round(4.*sigma));
 for(int i=-radius;i<=radius;i++){
  vec2 w=exp(-.5*float(i*i)/vec2(sigma*sigma,25.*sigma*sigma));
  if(abs(i)>fineRadius)w.x=0.;
  vec4 sampleValue=pixel(p+(vertical?ivec2(0,i):ivec2(i,0)));
  vec2 v=vertical?sampleValue.rg:vec2(dot(sampleValue.rgb,luma));
  sum+=v*w;weight+=w;
 }
 outColor=vec4(sum/weight,0.,1.);
}`;
const grade = shared + `
uniform sampler2D blurred;
uniform float exposure,contrast,microcontrast,tint,temperature,saturation;
void main(){
 ivec2 p=ivec2(gl_FragCoord.xy);vec3 x=pixel(p).rgb;
 if(microcontrast!=0.){vec2 b=texelFetch(blurred,p,0).rg;x+=microcontrast*(b.r-b.g);}
 x*=exp2(exposure);float y=dot(x,luma);
 if(contrast!=1.){float b=clamp(y,.000001,.999999);float target=1./(1.+exp(-contrast*(log(b)-log(1.-b))));if(y>0.&&y<1.)x+=target-y;}
 if(tint!=0.||temperature!=0.){y=dot(x,luma);x*=exp(vec3(.12*temperature+.06*tint,-.06*tint,-.12*temperature+.06*tint));x*=y/max(dot(x,luma),.000001);}
 y=dot(x,luma);x=vec3(y)+saturation*(x-vec3(y));outColor=vec4(clamp(x,0.,1.),1.);
}`;

export class PostCorrectPreview {
    constructor(canvas) {
        this.canvas=canvas;
        const gl=canvas.getContext('webgl2',{alpha:false,antialias:false,preserveDrawingBuffer:true});
        if(!gl||!gl.getExtension('EXT_color_buffer_float'))throw Error('WebGL2 float targets unavailable');
        this.gl=gl;this.width=0;this.height=0;this.blurDirty=true;
        this.programs=[this.program(blur),this.program(grade)];
        this.textures=[this.texture(),this.texture(),this.texture()];
        this.framebuffer=gl.createFramebuffer();
        gl.disable(gl.DITHER);gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL,true);
        gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL,gl.NONE);
    }
    program(fragment) {
        const gl=this.gl,p=gl.createProgram(),shaders=[];
        for(const [type,source] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fragment]]){
            const s=gl.createShader(type);gl.shaderSource(s,source);gl.compileShader(s);
            if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));
            gl.attachShader(p,s);shaders.push(s);
        }
        gl.linkProgram(p);for(const s of shaders)gl.deleteShader(s);
        if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(p));
        return p;
    }
    texture(){const g=this.gl,t=g.createTexture();g.bindTexture(g.TEXTURE_2D,t);for(const p of [g.TEXTURE_MIN_FILTER,g.TEXTURE_MAG_FILTER])g.texParameteri(g.TEXTURE_2D,p,g.NEAREST);for(const p of [g.TEXTURE_WRAP_S,g.TEXTURE_WRAP_T])g.texParameteri(g.TEXTURE_2D,p,g.CLAMP_TO_EDGE);return t;}
    bind(texture,unit=0){const g=this.gl;g.activeTexture(g.TEXTURE0+unit);g.bindTexture(g.TEXTURE_2D,texture);}
    uniform(program,name,value){const g=this.gl;g.uniform1f(g.getUniformLocation(program,name),value);}
    render(image,values,changed=true,sourceHeight=null) {
        const g=this.gl,w=image.videoWidth||image.naturalWidth||image.width,h=image.videoHeight||image.naturalHeight||image.height;
        if(!w||!h)return;
        if(w!==this.width||h!==this.height){
            if(Math.max(w,h)>g.getParameter(g.MAX_TEXTURE_SIZE))throw Error('Video exceeds browser texture capacity');
            this.width=w;this.height=h;this.canvas.width=w;this.canvas.height=h;
            for(const t of this.textures.slice(1)){this.bind(t);g.texImage2D(g.TEXTURE_2D,0,g.RGBA32F,w,h,0,g.RGBA,g.FLOAT,null);}
            changed=true;
        }
        g.viewport(0,0,w,h);
        if(changed){this.bind(this.textures[0]);g.texImage2D(g.TEXTURE_2D,0,g.RGBA,g.RGBA,g.UNSIGNED_BYTE,image);this.blurDirty=true;}
        if(values.microcontrast&&this.blurDirty){
            const p=this.programs[0];g.useProgram(p);g.uniform2i(g.getUniformLocation(p,'size'),w,h);
            // OpenCV float Gaussian uses a four-sigma radius. Proxy radius scales explicitly.
            this.uniform(p,'sigma',Math.max(.6,(sourceHeight||h)/544)*(h/(sourceHeight||h)));
            g.bindFramebuffer(g.FRAMEBUFFER,this.framebuffer);
            for(let pass=0;pass<2;pass++){
                this.bind(this.textures[pass]);g.framebufferTexture2D(g.FRAMEBUFFER,g.COLOR_ATTACHMENT0,g.TEXTURE_2D,this.textures[pass+1],0);
                if(g.checkFramebufferStatus(g.FRAMEBUFFER)!==g.FRAMEBUFFER_COMPLETE)throw Error('Float preview framebuffer incomplete');
                g.uniform1i(g.getUniformLocation(p,'vertical'),pass);g.drawArrays(g.TRIANGLES,0,3);
            }
            this.blurDirty=false;
        }
        const p=this.programs[1];g.bindFramebuffer(g.FRAMEBUFFER,null);g.useProgram(p);
        this.bind(this.textures[0]);this.bind(this.textures[2],1);
        g.uniform1i(g.getUniformLocation(p,'blurred'),1);g.uniform2i(g.getUniformLocation(p,'size'),w,h);
        for(const [name,value] of Object.entries(values))if(name!=='time')this.uniform(p,name,value);
        g.drawArrays(g.TRIANGLES,0,3);
    }
    dispose(){const g=this.gl;for(const p of this.programs)g.deleteProgram(p);for(const t of this.textures)g.deleteTexture(t);g.deleteFramebuffer(this.framebuffer);}
}
