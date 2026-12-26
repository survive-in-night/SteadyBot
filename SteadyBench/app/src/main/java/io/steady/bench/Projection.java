package io.steady.bench;

import static android.opengl.EGL14.*;
import static android.opengl.GLES31.*;

import android.opengl.*;
import java.nio.*;

// One invocation per output channel. GPU work is submitted before blocking on HTP.
final class Projection implements AutoCloseable {
  final EGLDisplay d = eglGetDisplay(EGL_DEFAULT_DISPLAY);
  final EGLContext ctx;
  final EGLSurface surface;
  final int[] ids = new int[3];
  final int program;
  final int cut;

  Projection(byte[] weights, int cut) {
    this.cut = cut;
    int[] count = new int[1];
    EGLConfig[] config = new EGLConfig[1];
    if (!eglInitialize(d, null, 0, null, 0)
        || !eglChooseConfig(
            d,
            new int[] {EGL_RENDERABLE_TYPE, 64, EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_NONE},
            0,
            config,
            0,
            1,
            count,
            0)
        || count[0] == 0) throw new IllegalStateException("EGL");
    ctx =
        eglCreateContext(
            d, config[0], EGL_NO_CONTEXT, new int[] {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE}, 0);
    surface =
        eglCreatePbufferSurface(d, config[0], new int[] {EGL_WIDTH, 1, EGL_HEIGHT, 1, EGL_NONE}, 0);
    if (!eglMakeCurrent(d, surface, surface, ctx)) throw new IllegalStateException("EGL current");
    // The first motor projection has 131 inputs and 128 outputs. The split point
    // is a multiple of 32 so each workgroup owns a complete set of output rows.
    int shader = glCreateShader(GL_COMPUTE_SHADER);
    glShaderSource(
        shader,
        "#version 310 es\nlayout(local_size_x=32) in;"
            + "layout(std430,binding=0) readonly buffer A{float w[];};"
            + "layout(std430,binding=1) readonly buffer B{float x[];};"
            + "layout(std430,binding=2) writeonly buffer C{float y[];};"
            + "void main(){int j=int(gl_GlobalInvocationID.x)+"
            + cut
            + ";float s=0.;for(int i=0;i<131;i++)s+=x[i]*w[j*131+i];y[j]=s;}");
    glCompileShader(shader);
    glGetShaderiv(shader, GL_COMPILE_STATUS, count, 0);
    if (count[0] == 0) throw new IllegalStateException(glGetShaderInfoLog(shader));
    program = glCreateProgram();
    glAttachShader(program, shader);
    glLinkProgram(program);
    glDeleteShader(shader);
    glGetProgramiv(program, GL_LINK_STATUS, count, 0);
    if (count[0] == 0) throw new IllegalStateException(glGetProgramInfoLog(program));
    glUseProgram(program);
    // Bindings 0, 1 and 2 hold the static weight matrix, input vector and output vector.
    glGenBuffers(3, ids, 0);
    for (int i = 0; i < 3; i++) {
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, i, ids[i]);
      glBufferData(
          GL_SHADER_STORAGE_BUFFER,
          i == 0 ? weights.length : i == 1 ? 524 : 512,
          i == 0 ? ByteBuffer.allocateDirect(weights.length).put(weights).rewind() : null,
          GL_DYNAMIC_DRAW);
    }
    if (glGetError() != 0) throw new IllegalStateException("SSBO");
  }

  void launch(FloatBuffer x) {
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ids[1]);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, 524, x);
    glDispatchCompute((128 - cut) / 32, 1, 1);
    // Make shader writes visible to the later buffer map. Flush submits work
    // without waiting for it to finish on the GPU.
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glFlush();
  }

  void collect(FloatBuffer y) {
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ids[2]);
    ByteBuffer b = (ByteBuffer) glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, 512, GL_MAP_READ_BIT);
    if (b == null) throw new IllegalStateException("GPU read");
    b.order(ByteOrder.nativeOrder());
    // Only copy the GPU suffix. The caller has already populated the HTP prefix.
    for (int j = cut; j < 128; j++) y.put(j, b.getFloat(j * 4));
    if (!glUnmapBuffer(GL_SHADER_STORAGE_BUFFER)) throw new IllegalStateException("GPU sync");
  }

  public void close() {
    glDeleteBuffers(3, ids, 0);
    glDeleteProgram(program);
    eglMakeCurrent(d, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroySurface(d, surface);
    eglDestroyContext(d, ctx);
    eglTerminate(d);
  }
}
