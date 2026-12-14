#version 330
in vec3 position, normal, color;
uniform mat4 vp, model;
out vec3 p,n,albedo;
void main(){
    p=(model*vec4(position,1)).xyz;
    n=mat3(model)*normal;
    albedo=color;
    gl_Position=vp*vec4(p,1);
}
