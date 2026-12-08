// Pano tour viewer: loads tour.json written by the PanoCapture Unreal plugin.
//
// Unreal space: X forward, Y right, Z up, centimeters (left-handed).
// three.js space: meters, Y up, right-handed. We map UE (x, y, z) -> three (y, z, -x),
// so UE +X (the default pano center) is three -Z (the default camera forward).

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { computeBoundsTree, acceleratedRaycast, MeshBVH } from 'three-mesh-bvh';

// Bounding-volume hierarchy for raycasts: the cursor tests the scene mesh every frame, which would be far too
// slow against hundreds of thousands of triangles without it.
THREE.BufferGeometry.prototype.computeBoundsTree = computeBoundsTree;
THREE.Mesh.prototype.raycast = acceleratedRaycast;

const CM = 0.01;
// Timings measured from a Matterport recording: a walk is about half a second of motion, a trip out to the
// dollhouse or the plan about one second.
const TRANSITION_MIN_MS = 500;       // walk duration grows a little with distance
const TRANSITION_MAX_MS = 850;
const TRANSITION_MS_PER_METER = 45;
const FLY_MS = 700;                  // dollhouse <-> plan
const DOLLHOUSE_FLY_MS = 1000;       // 360 <-> dollhouse or plan, with the photo dissolving into the model
const PLAN_FOV = 14;                 // degrees; the top view looks almost orthographic, like a drawn plan
// The view is set by its horizontal FOV, like Matterport: a fixed vertical FOV becomes ultra-wide on a wide screen
// (75 degrees vertical is 107 across at 16:9), and a flat projection that wide stretches everything near the edges.
const VIEW_HFOV = 90;               // degrees across a landscape screen
const VIEW_MAX_VFOV = 70;           // degrees top to bottom, the limit on portrait screens
const ZOOM_MIN = 0.3;               // scroll zoom, as a factor on tan(fov / 2): 0.3 is about 3x magnification
const ZOOM_MAX = 1.15;
const AUTO_NEIGHBOR_RADIUS = 15;    // meters
const AUTO_NEIGHBOR_MAX = 8;
// Floor circles keep one size in the world, so far ones look small but never stretched.
const MARKER_RADIUS = 0.22;         // meters
const MARKER_SECTOR_DEG = 16;       // points closer together than this (seen from here) count as one direction
const MARKER_OPACITY = 0.85;
const MARKER_OPACITY_BEHIND = 0.5;  // the second point in a direction, behind the nearest one
const CURSOR_RADIUS = 0.3;
const CEILING_ABOVE_FLOOR = 2.7;    // meters, proxy geometry when a pano has no depth
const DOLLHOUSE_CUT = 2.3;          // meters above the floor; higher surfaces are cut away
const DOLLHOUSE_RANGE = 25;         // meters from a capture point
// The dollhouse from the scene mesh keeps the inside of the building: surfaces within this horizontal distance of a
// capture point, with something overhead (a ceiling, the floor above, a roof). Yards, trees and terrain seen through
// windows have open sky above them and are left out.
const DOLLHOUSE_REACH = 4;          // meters
const DOLLHOUSE_COVER_CELL = 0.25;  // meters, the overhead test's grid
const DOLLHOUSE_COVER_HEIGHT = 8;   // meters above a floor that still counts as overhead
const DOLLHOUSE_GRID = 256;         // mesh columns per pano
const STYLE_SWATCHES = ['#e8e2d6', '#9aa5ad', '#4a5560', '#c9a46a']; // style swatches without a tour.json `color`
const STYLE_PREVIEW_HIDE_MS = 250;
const DOLLHOUSE_GHOST_OPACITY = 0.3;  // floors other than the selected one, seen through in the dollhouse
const STAIR_PROMPT_RADIUS = 4;      // meters: points this close to a stair's end (and seeing it) offer the stair too
const STYLE_FADE_MS = 600;          // switching styles cross-fades the photo where you stand
const DOLLHOUSE_GHOST_HOVER_OPACITY = 0.6; // a faint floor under the pointer: clicking it selects that floor
// Background preloading (see startPrefetch): compressed files only, two at a time, while the view is still.
const PREFETCH_CONCURRENCY = 2;
const PREFETCH_BUDGET_BYTES = 400 * 2 ** 20;
const BACKGROUND_SLICE_MS = 6;      // background work (dollhouse) gives the frame back after this long
const FOREGROUND_SLICE_MS = 40;     // ... and this long once the visitor is waiting for it
// Guided tour: a while at each point, turning slowly, then face the next point and walk there.
const GUIDED_DWELL_MS = 5000;
const GUIDED_PAN_DEG_PER_S = 6;
const GUIDED_TURN_MS = 900;
const GUIDED_WALK_MAX = 12;         // meters; a point farther away (or on another floor) is jumped to
const GUIDED_ROOM_CHANGE = 3;       // meters added to a step into another room, so each room is finished first
const GUIDED_FLOOR_CHANGE = 1000;   // ... and to a step onto another floor, so each floor is
const MEASURE_END_RADIUS = 0.06;    // meters, the rings at either end of a measurement
// The room under the pointer in the dollhouse and the plan takes this much of the accent colour (--accent in
// viewer.css); a white lift didn't show on white walls.
const ROOM_HIGHLIGHT = 0.25;
const ROOM_HIGHLIGHT_RGB = [0x1f / 255, 0x8a / 255, 0x99 / 255];
const HINT_MS = 9000;               // the first-visit hint goes after this long, or at the first drag or click
// Visitors who ask their system for less motion get walks and flights in half the time, and no turning while the
// guided tour waits.
const REDUCED_MOTION = !!globalThis.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
const MOTION = REDUCED_MOTION ? 0.5 : 1;
const IS_MOBILE = (
  !!globalThis.navigator?.userAgentData?.mobile
  || /Android|iPhone|iPad|iPod|Mobile|Tablet/i.test(globalThis.navigator?.userAgent || '')
  || (!!globalThis.matchMedia?.('(pointer: coarse)').matches && Math.min(globalThis.screen?.width || innerWidth, globalThis.screen?.height || innerHeight) <= 1024)
);
const MOBILE_PREFETCH_CONCURRENCY = 1;
const MOBILE_PREFETCH_BUDGET_BYTES = 24 * 2 ** 20;
const MOBILE_MAX_PANO_WIDTH = 4096;
const MOBILE_DOLLHOUSE_TEX_WIDTH = 1024;
const MOBILE_MAX_DEPTH_WIDTH = 1024;

const $ = (id) => document.getElementById(id);
const isFiniteVector = (v) => Number.isFinite(v.x) && Number.isFinite(v.y) && Number.isFinite(v.z);
const toThree = (x, y, z) => new THREE.Vector3(y * CM, z * CM, -x * CM);

/** Releases the CPU-side pixel buffer once a texture has been uploaded to WebGL or disposed. */
function releaseTextureSource(texture) {
  const img = texture?.image;
  if (!img) return;
  if (typeof ImageBitmap !== 'undefined' && img instanceof ImageBitmap) {
    img.close();
    texture.image = null;
  } else if (texture.userData?.releaseDataAfterUpload && img.data) {
    texture.image = { width: img.width, height: img.height, data: null };
  }
}

function disposeTexture(texture) {
  if (!texture) return;
  releaseTextureSource(texture);
  texture.dispose();
  texture.userData.uploaded = false;
  texture.userData.disposed = true;
}

/** Resilient off-thread bitmap decode with resize fallback for browsers that reject createImageBitmap options. */
async function decodeImageBitmap(blob, options = {}) {
  const base = { imageOrientation: 'from-image', premultiplyAlpha: 'none', colorSpaceConversion: 'none', ...options };
  try {
    return await createImageBitmap(blob, base);
  } catch {
    const { resizeWidth, resizeHeight } = options;
    let source;
    try {
      source = await createImageBitmap(blob);
    } catch {
      const url = URL.createObjectURL(blob);
      try {
        source = await new Promise((resolve, reject) => {
          const img = new Image();
          img.onload = () => resolve(img);
          img.onerror = reject;
          img.src = url;
        });
      } finally {
        URL.revokeObjectURL(url);
      }
    }
    if (resizeWidth && resizeHeight && (source.width > resizeWidth || source.height > resizeHeight)) {
      const canvas = document.createElement('canvas');
      canvas.width = resizeWidth;
      canvas.height = resizeHeight;
      canvas.getContext('2d').drawImage(source, 0, 0, resizeWidth, resizeHeight);
      if (typeof ImageBitmap !== 'undefined' && source instanceof ImageBitmap) source.close();
      return canvas;
    }
    return source;
  }
}

// --- pano math shared by the CPU side ---------------------------------------------------------

/** three world direction -> [x, y, z] in the pano's own Unreal frame (heading removed). */
function panoLocal(dir, heading) {
  const x = -dir.z, y = dir.x, z = dir.y;
  const c = Math.cos(-heading), s = Math.sin(-heading);
  return [c * x - s * y, s * x + c * y, z];
}

/** Distance (m) from a point's lens along a three world direction; 0 means no surface. */
function depthAlong(point, dir) {
  const depth = point.depth;
  if (!depth) return 0;
  const n = dir.clone().normalize();
  const [x, y, z] = panoLocal(n, point.headingRad);
  const u = Math.atan2(y, x) / (2 * Math.PI) + 0.5;
  const v = 0.5 - Math.asin(THREE.MathUtils.clamp(z, -1, 1)) / Math.PI;
  const px = ((Math.floor(u * depth.w) % depth.w) + depth.w) % depth.w;
  const py = Math.min(Math.floor(v * depth.h), depth.h - 1);
  return depth.data[py * depth.w + px];
}

/** Like depthAlong, but bilinear where the four nearest texels agree (smooth surfaces), nearest across edges. */
function depthAlongSmooth(point, dir) {
  const depth = point.depth;
  if (!depth) return 0;
  const [x, y, z] = panoLocal(dir.clone().normalize(), point.headingRad);
  const fx = (Math.atan2(y, x) / (2 * Math.PI) + 0.5) * depth.w - 0.5;
  const fy = (0.5 - Math.asin(THREE.MathUtils.clamp(z, -1, 1)) / Math.PI) * depth.h - 0.5;
  const x0 = Math.floor(fx), y0 = Math.floor(fy);
  const tx = fx - x0, ty = fy - y0;
  const wrap = (v) => ((v % depth.w) + depth.w) % depth.w;
  const row = (v) => THREE.MathUtils.clamp(v, 0, depth.h - 1);
  const a = depth.data[row(y0) * depth.w + wrap(x0)];
  const b = depth.data[row(y0) * depth.w + wrap(x0 + 1)];
  const c = depth.data[row(y0 + 1) * depth.w + wrap(x0)];
  const d = depth.data[row(y0 + 1) * depth.w + wrap(x0 + 1)];
  const lo = Math.min(a, b, c, d), hi = Math.max(a, b, c, d);
  if (lo <= 0 || hi > lo * 1.08) return ty < 0.5 ? (tx < 0.5 ? a : b) : (tx < 0.5 ? c : d);
  return (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty;
}

/** Can this point's camera see a world position? */
function sees(point, position, slack = 0.15) {
  const dir = position.clone().sub(point.pos);
  const distance = dir.length();
  const surface = depthAlong(point, dir);
  return surface === 0 || distance <= surface + Math.max(slack, surface * 0.03);
}

// --- Matterport-style circles ----------------------------------------------------------------
// Drawn from a signed distance per pixel instead of a texture, so they stay sharp however close you get,
// and seen flat along the floor they don't smear the way a mipmapped texture does.

/** Size of the circle quad relative to the circle's radius; the halo fills the margin. */
const CIRCLE_QUAD = 2.5;

/**
 * style 'marker': the floor circles (thin ring, a see-through fill). 'cursor': the ring under the mouse, thicker,
 * with a faint dark centre.
 */
const CIRCLE_STYLES = {
  marker: { ring: 0.055, ringAlpha: 0.95, fill: new THREE.Vector4(1, 1, 1, 0.18), halo: 0.12 },
  cursor: { ring: 0.1, ringAlpha: 0.8, fill: new THREE.Vector4(0.12, 0.12, 0.12, 0.06), halo: 0.2 },
  // A stair: a link to a point on another floor. Filled with the accent colour (--accent) so the way up stands out.
  stairs: { ring: 0.07, ringAlpha: 0.95, fill: new THREE.Vector4(0.12, 0.54, 0.6, 0.6), halo: 0.16 },
};

function makeCircleMaterial(opacity, style = 'marker') {
  const s = CIRCLE_STYLES[style];
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    transparent: true,
    depthTest: false,
    depthWrite: false,
    uniforms: {
      uOpacity: { value: opacity },
      uRingHalf: { value: s.ring },
      uRingAlpha: { value: s.ringAlpha },
      uFill: { value: s.fill.clone() },
      uHalo: { value: s.halo },
    },
    vertexShader: /* glsl */`
      out vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }`,
    fragmentShader: /* glsl */`
      precision highp float;
      in vec2 vUv;
      uniform float uOpacity, uRingHalf, uRingAlpha, uHalo;
      uniform vec4 uFill;
      out vec4 outColor;

      // Straight-alpha "over": src on top of dst.
      vec4 over(vec4 src, vec4 dst) {
        float a = src.a + dst.a * (1.0 - src.a);
        return a > 0.0 ? vec4((src.rgb * src.a + dst.rgb * dst.a * (1.0 - src.a)) / a, a) : vec4(0.0);
      }

      void main() {
        // Distance from the center in circle radii (1 = the ring).
        float d = length(vUv - 0.5) * ${CIRCLE_QUAD.toFixed(2)};
        // One pixel in the same units, from the screen-space derivatives: edges are antialiased to exactly one
        // pixel at any distance or angle, and the ring never gets thinner than about a pixel and a half.
        float px = max(fwidth(d), 1e-5);
        float ringHalf = max(uRingHalf, px * 0.75);
        float inner = 1.0 - ringHalf;

        float halo = uHalo * (1.0 - smoothstep(0.9, 1.25, d));                          // soft shadow, reads on bright floors
        float fill = uFill.a * (1.0 - smoothstep(inner - px, inner + px, d));           // see-through disc inside the ring
        float ring = uRingAlpha * (1.0 - smoothstep(-px, px, abs(d - 1.0) - ringHalf));

        vec4 color = over(vec4(1.0, 1.0, 1.0, ring), over(vec4(uFill.rgb, fill), vec4(0.0, 0.0, 0.0, halo)));
        outColor = vec4(color.rgb, color.a * uOpacity);
      }`,
  });
}

// --- pano shader -----------------------------------------------------------------------------
// A full-screen triangle that looks up two panoramas. Standing still it is an exact lookup. While
// moving, each pano is ray-traced against its own depth map, so the walk has real parallax.
// Panos without depth fall back to a room-shaped proxy (cylinder + floor + ceiling).

// Pano lookups shared by the full-screen shader and the projective mesh material.
const PANO_GLSL = /* glsl */`
    vec2 panoUV(vec3 dir, float heading) {
      vec3 ue = vec3(-dir.z, dir.x, dir.y);            // three -> Unreal
      float ch = cos(-heading), sh = sin(-heading);    // into the pano's own frame
      vec3 l = vec3(ch * ue.x - sh * ue.y, sh * ue.x + ch * ue.y, ue.z);
      return vec2(atan(l.y, l.x) / 6.28318531 + 0.5, 0.5 - asin(clamp(l.z, -1.0, 1.0)) / 3.14159265);
    }

    // Bilinear on smooth surfaces, nearest across edges (blending foreground into background would invent geometry).
    float depthAtUV(sampler2D depth, vec2 uv) {
      ivec2 size = textureSize(depth, 0);
      vec2 p = uv * vec2(size) - 0.5;
      vec2 f = p - floor(p);
      ivec2 i = ivec2(floor(p));
      // Wrap around the longitude seam. Not with %: GLSL leaves it undefined for negative numbers. The taps stay
      // within a couple of texels of [0, size), so one step either way is enough.
      int x0 = i.x;
      if (x0 < 0) x0 += size.x;
      else if (x0 >= size.x) x0 -= size.x;
      int x1 = x0 + 1;
      if (x1 >= size.x) x1 -= size.x;
      int y0 = clamp(i.y, 0, size.y - 1);
      int y1 = clamp(i.y + 1, 0, size.y - 1);
      float a = texelFetch(depth, ivec2(x0, y0), 0).r;
      float b = texelFetch(depth, ivec2(x1, y0), 0).r;
      float c = texelFetch(depth, ivec2(x0, y1), 0).r;
      float d = texelFetch(depth, ivec2(x1, y1), 0).r;
      float lo = min(min(a, b), min(c, d));
      float hi = max(max(a, b), max(c, d));
      if (lo <= 0.0 || hi > lo * 1.08) {
        return f.y < 0.5 ? (f.x < 0.5 ? a : b) : (f.x < 0.5 ? c : d);
      }
      return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
    }

    float depthNearestUV(sampler2D depth, vec2 uv) {
      ivec2 size = textureSize(depth, 0);
      int x = int(floor(uv.x * float(size.x)));
      if (x < 0) x += size.x;
      else if (x >= size.x) x -= size.x;
      int y = clamp(int(floor(uv.y * float(size.y))), 0, size.y - 1);
      return texelFetch(depth, ivec2(x, y), 0).r;
    }

    float depthAt(sampler2D depth, vec3 dir, float heading) {
      return depthAtUV(depth, panoUV(dir, heading));
    }

    vec4 samplePano(sampler2D tex, vec3 dir, float heading) {
      vec2 uv = panoUV(dir, heading);
      // Pick derivatives that don't jump at the longitude seam, so mip selection stays sane there.
      vec2 uvAlt = vec2(fract(uv.x + 0.5), uv.y);
      vec2 dx = dFdx(uv), dy = dFdy(uv);
      vec2 dxAlt = dFdx(uvAlt), dyAlt = dFdy(uvAlt);
      if (abs(dxAlt.x) < abs(dx.x)) dx.x = dxAlt.x;
      if (abs(dyAlt.x) < abs(dy.x)) dy.x = dyAlt.x;
      return textureGrad(tex, uv, dx, dy);
    }

`;

const emptyDepth = new THREE.DataTexture(new Float32Array([0]), 1, 1, THREE.RedFormat, THREE.FloatType);
emptyDepth.minFilter = emptyDepth.magFilter = THREE.NearestFilter;
emptyDepth.generateMipmaps = false;
emptyDepth.needsUpdate = true;

const panoMaterial = new THREE.ShaderMaterial({
  glslVersion: THREE.GLSL3,
  depthTest: false,
  depthWrite: false,
  // Drawn after the solid meshes, so it can dissolve over the dollhouse while the camera flies between them.
  transparent: true,
  uniforms: {
    uOpacity: { value: 1 },
    uTexA: { value: null }, uTexB: { value: null },
    uDepthA: { value: emptyDepth }, uDepthB: { value: emptyDepth },
    uHasDepthA: { value: 0 }, uHasDepthB: { value: 0 },
    uInfinite: { value: 0 },
    uCenterA: { value: new THREE.Vector3() }, uCenterB: { value: new THREE.Vector3() },
    uHeadingA: { value: 0 }, uHeadingB: { value: 0 },
    uFloorA: { value: 0 }, uFloorB: { value: 0 },
    uRadius: { value: 4 },
    uMix: { value: 0 },
    uCamPos: { value: new THREE.Vector3() },
    uInvProj: { value: new THREE.Matrix4() },
    uCamWorld: { value: new THREE.Matrix4() },
  },
  vertexShader: /* glsl */`
    out vec2 vNdc;
    void main() {
      vNdc = position.xy;
      gl_Position = vec4(position.xy, 0.0, 1.0);
    }`,
  fragmentShader: /* glsl */`
    precision highp float;
    in vec2 vNdc;
    uniform sampler2D uTexA, uTexB, uDepthA, uDepthB;
    uniform float uHasDepthA, uHasDepthB, uInfinite;
    uniform vec3 uCenterA, uCenterB;
    uniform float uHeadingA, uHeadingB, uFloorA, uFloorB, uRadius, uMix, uOpacity;
    uniform vec3 uCamPos;
    uniform mat4 uInvProj, uCamWorld;
    out vec4 outColor;

    const float CEILING = ${CEILING_ABOVE_FLOOR.toFixed(2)};

    ${PANO_GLSL}
    // March the ray against the pano's depth. A real hit is the ray crossing a surface from in front of it.
    // Crossing into space the pano never saw (behind a foreground edge) is skipped, and the result is
    // marked uncertain (w < 1) so the other pano, which may have seen that space, takes over.
    vec4 traceDepth(vec3 o, vec3 d, vec3 c, float heading, sampler2D depth) {
      const int STEPS = ${IS_MOBILE ? 28 : 48};
      const float FAR = 40.0;
      float prevT = 0.0;
      bool prevInFront = true;
      float confidence = 1.0;
      for (int i = 1; i <= STEPS; i++) {
        float f = float(i) / float(STEPS);
        float t = FAR * f * f;
        vec3 v = o + d * t - c;
        float r = length(v);
        float s = depthAt(depth, v / r, heading);
        bool inFront = s <= 0.0 || r < s;
        if (!inFront && prevInFront) {
          float lo = prevT, hi = t;
          for (int k = 0; k < ${IS_MOBILE ? 5 : 7}; k++) {
            float m = 0.5 * (lo + hi);
            vec3 vm = o + d * m - c;
            float rm = length(vm);
            float sm = depthAt(depth, vm / rm, heading);
            if (sm > 0.0 && rm >= sm) hi = m; else lo = m;
          }
          vec3 vh = o + d * hi - c;
          float rh = length(vh);
          float sh = depthAt(depth, vh / rh, heading);
          if ((rh - sh) < max(0.08, sh * 0.06)) {
            return vec4(vh / rh, confidence);
          }
          confidence = 0.0; // slipped behind an edge: this pano can't know what is here
        }
        prevT = t;
        prevInFront = inFront;
      }
      return vec4(d, confidence); // nothing hit: sky, infinitely far away
    }

    vec3 traceProxy(vec3 o, vec3 d, vec3 c, float floorY) {
      vec2 oc = o.xz - c.xz;
      vec2 dd = d.xz;
      float a = dot(dd, dd);
      float b = dot(oc, dd);
      float k = dot(oc, oc) - uRadius * uRadius;
      float t = 1e6;
      if (a > 1e-6) {
        float disc = b * b - a * k;
        if (disc > 0.0) {
          float tc = (-b + sqrt(disc)) / a;
          if (tc > 0.0) t = tc;
        }
      }
      if (d.y < -1e-5) t = min(t, (floorY - o.y) / d.y);
      if (d.y > 1e-5) t = min(t, (floorY + CEILING - o.y) / d.y);
      vec3 v = o + d * max(t, 0.0) - c;
      return dot(v, v) < 1e-8 ? d : normalize(v);
    }

    vec4 lookupDirection(vec3 o, vec3 d, vec3 c, float heading, float floorY, sampler2D depth, float hasDepth) {
      // Behind the proxy mesh only far things (sky, landscape) remain: treat them as infinitely far.
      if (uInfinite > 0.5 || distance(o, c) < 1e-3) return vec4(d, 1.0);
      return hasDepth > 0.5 ? traceDepth(o, d, c, heading, depth) : vec4(traceProxy(o, d, c, floorY), 1.0);
    }

    void main() {
      vec4 v = uInvProj * vec4(vNdc, 1.0, 1.0);
      vec3 d = normalize(mat3(uCamWorld) * (v.xyz / v.w));
      vec4 hitA = lookupDirection(uCamPos, d, uCenterA, uHeadingA, uFloorA, uDepthA, uHasDepthA);
      vec4 a = samplePano(uTexA, hitA.xyz, uHeadingA);
      if (uMix <= 0.0) { outColor = vec4(a.rgb, uOpacity); return; }
      vec4 hitB = lookupDirection(uCamPos, d, uCenterB, uHeadingB, uFloorB, uDepthB, uHasDepthB);
      vec4 b = samplePano(uTexB, hitB.xyz, uHeadingB);
      // Each pano fills the other's gaps: weight by the crossfade and by how sure each one is.
      float wa = (1.0 - uMix) * hitA.w;
      float wb = uMix * hitB.w;
      float sum = wa + wb;
      vec4 color = sum > 1e-3 ? (a * wa + b * wb) / sum : mix(a, b, uMix);
      outColor = vec4(color.rgb, uOpacity);
    }`,
});

// ---------------------------------------------------------------------------------------------
// Projective texturing onto the exported scene mesh. Each fragment takes color from up to four panos,
// weighted by how much each one should count (crossfade, distance), whether it actually saw that spot
// (checked against its depth map) and, while walking, how close its view angle is to the camera's.
// Both panos land on exactly the same surfaces, so walls stay put and nothing tears.

const SLOTS = 4;

// Shared by the projective material and its depth-only pass: the same expression gives bit-identical depth, so the
// ghosted floors' colour pass lands exactly on the depth its own pre-pass wrote.
const PROJECTIVE_VERTEX = /* glsl */`
      out vec3 vWorld;
      void main() {
        vec4 world = modelMatrix * vec4(position, 1.0);
        vWorld = world.xyz;
        gl_Position = projectionMatrix * viewMatrix * world;
      }`;

const PROJECTIVE_VISIBILITY_GLSL = /* glsl */`
      // How much of this spot the pano actually saw (0..1), from its depth map. Four taps around the lookup soften
      // silhouettes so blends don't stair-step. Fragments on the sky sphere (far away) only take a pano's color
      // where that pano saw nothing nearby in that direction; otherwise near objects get painted into the sky.
      // gap: how far in front of this spot the pano's view was blocked, relative to distance (0 = seen).
      float evalSeen(float s, float r, inout float gap) {
        if (r > uFar * 2.0) {
          bool open = s <= 0.0 || s > uFar;
          gap = min(gap, open ? 0.0 : 1.0);
          return open ? 1.0 : 0.0;
        }
        if (s <= 0.0) return 0.0;
        float tolerance = 0.04 + 0.015 * r;
        gap = min(gap, max(r - s, 0.0) / max(r, 0.5));
        // A walk needs occlusion only. The dollhouse needs a matching captured surface on either side of an edge.
        float error = uUseFallbackColor > 0.5 ? abs(r - s) : r - s;
        return 1.0 - smoothstep(tolerance, tolerance * 3.0, error);
      }

      float visibility(sampler2D depth, vec3 dir, float heading, float r, out float gap) {
        vec2 uv = panoUV(dir, heading);
        vec2 texel = 1.0 / vec2(textureSize(depth, 0));
        gap = 1e3;
        // Center tap uses edge-aware bilinear depth; the 4 soft-edge ring taps use nearest texels (2.5x fewer fetches).
        float center = evalSeen(depthAtUV(depth, uv), r, gap);
        // In dollhouse mode (uUseFallbackColor > 0.5) gap is unused, so center == 0 guarantees visibility == 0.
        if (uUseFallbackColor > 0.5 && center <= 0.0) return 0.0;
        float ring = 0.0, ringMin = 1.0;
        for (int k = 0; k < 4; k++) {
          vec2 o = vec2(k == 0 || k == 2 ? -0.7 : 0.7, k < 2 ? -0.7 : 0.7);
          float t = evalSeen(depthNearestUV(depth, uv + o * texel), r, gap);
          ring += t;
          ringMin = min(ringMin, t);
        }
        // Sky: every tap must be open, or a thin sliver of a nearby object's edge gets painted into the sky.
        if (r > uFar * 2.0) return center * ringMin;
        return center * mix(0.35, 1.0, ring * 0.25);
      }
`;

// Depth-only pre-pass material for 1M-triangle scene mesh walks: hardware Early-Z rejects all interior wall overdraw.
const WALK_DEPTH_MATERIAL = new THREE.ShaderMaterial({
  glslVersion: THREE.GLSL3,
  side: THREE.DoubleSide,
  colorWrite: false,
  depthWrite: true,
  vertexShader: PROJECTIVE_VERTEX,
  fragmentShader: /* glsl */`
    precision lowp float;
    out vec4 outColor;
    void main() { outColor = vec4(0.0); }`,
});

const PROJECTIVE_DEPTH_FRAGMENT = /* glsl */`
      precision highp float;
      in vec3 vWorld;
      uniform float uDistanceWeight, uUseFallbackColor, uClipY, uFar;
      uniform sampler2D uCover;
      uniform vec4 uCoverBounds;
      uniform float uHasCover;
      uniform vec3 uCenter[${SLOTS}];
      uniform float uHeading[${SLOTS}], uWeight[${SLOTS}], uHasDepth[${SLOTS}];
      uniform sampler2D uDepth0, uDepth1, uDepth2, uDepth3;
      out vec4 outColor;

      ${PANO_GLSL}
      ${PROJECTIVE_VISIBILITY_GLSL}

      float slotWeight(int i, sampler2D depth) {
        if (uWeight[i] <= 0.0) return 0.0;
        vec3 v = vWorld - uCenter[i];
        float r = max(length(v), 1e-4);
        vec3 dir = v / r;
        float gap = 0.0;
        float seen = uHasDepth[i] > 0.5 ? visibility(depth, dir, uHeading[i], r, gap) : 1.0;
        if (seen <= 0.0) return 0.0;
        float w = uWeight[i];
        if (uDistanceWeight > 0.5) w /= (0.05 + r * r * r * r);
        return w * seen;
      }

      void main() {
        if (vWorld.y > uClipY) discard;
        if (uHasCover > 0.5) {
          vec2 uv = (vWorld.xz - uCoverBounds.xy) / uCoverBounds.zw;
          if (any(lessThan(uv, vec2(0.0))) || any(greaterThanEqual(uv, vec2(1.0)))) discard;
          if (texture(uCover, uv).r < 0.5) discard;
        }
        if (uUseFallbackColor > 0.5) {
          float wsum = slotWeight(0, uDepth0);
          if (wsum <= 1e-5) wsum += slotWeight(1, uDepth1);
          if (wsum <= 1e-5) wsum += slotWeight(2, uDepth2);
          if (wsum <= 1e-5) wsum += slotWeight(3, uDepth3);
          if (wsum <= 1e-5) discard;
        }
        outColor = vec4(0.0);
      }`;

function makeProjectiveMaterial() {
  const uniforms = {
    uOpacity: { value: 1 },
    uCamPos: { value: new THREE.Vector3() },
    uUseAngle: { value: 1 },
    uDistanceWeight: { value: 0 },
    uFallback: { value: new THREE.Vector4(0.35, 0.35, 0.37, 1) },
    uUseFallbackColor: { value: 0 },
    uClipY: { value: 1e9 },
    uCover: { value: emptyDepth },
    uCoverBounds: { value: new THREE.Vector4(0, 0, 1, 1) },
    uHasCover: { value: 0 },
    uFar: { value: 60 },
    uHighlight: { value: 0 },
    uCenter: { value: Array.from({ length: SLOTS }, () => new THREE.Vector3()) },
    uHeading: { value: new Array(SLOTS).fill(0) },
    uWeight: { value: new Array(SLOTS).fill(0) },
    uHasDepth: { value: new Array(SLOTS).fill(0) },
  };
  for (let i = 0; i < SLOTS; i++) {
    uniforms[`uTex${i}`] = { value: null };
    uniforms[`uDepth${i}`] = { value: emptyDepth };
  }
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    side: THREE.DoubleSide,
    uniforms,
    vertexShader: PROJECTIVE_VERTEX,
    fragmentShader: /* glsl */`
      precision highp float;
      in vec3 vWorld;
      uniform vec3 uCamPos;
      uniform float uOpacity, uUseAngle, uDistanceWeight, uUseFallbackColor, uClipY, uFar, uHighlight;
      uniform vec4 uFallback;
      uniform sampler2D uCover;
      uniform vec4 uCoverBounds;
      uniform float uHasCover;
      uniform vec3 uCenter[${SLOTS}];
      uniform float uHeading[${SLOTS}], uWeight[${SLOTS}], uHasDepth[${SLOTS}];
      uniform sampler2D uTex0, uTex1, uTex2, uTex3, uDepth0, uDepth1, uDepth2, uDepth3;
      out vec4 outColor;

      ${PANO_GLSL}
      ${PROJECTIVE_VISIBILITY_GLSL}

      void addSlot(int i, sampler2D tex, sampler2D depth, vec3 camDir, inout vec4 acc, inout float wsum, inout vec4 soft, inout float softSum) {
        if (uWeight[i] <= 0.0) return;
        vec3 v = vWorld - uCenter[i];
        float r = max(length(v), 1e-4);
        vec3 dir = v / r;
        float gap = 0.0;
        float seen = uHasDepth[i] > 0.5 ? visibility(depth, dir, uHeading[i], r, gap) : 1.0;
        if (uUseFallbackColor > 0.5 && seen <= 0.0) return;
        float w = uWeight[i];
        // Unstructured-lumigraph style: prefer the pano that sees this spot from the camera's direction.
        if (uUseAngle > 0.5) w *= exp(-8.0 * (1.0 - max(dot(dir, camDir), 0.0)));
        // Dollhouse: the closest pano that sees a spot has the sharpest, least stretched view of it.
        if (uDistanceWeight > 0.5) w /= (0.05 + r * r * r * r);
        vec4 c = samplePano(tex, dir, uHeading[i]);
        acc += c * (w * seen);
        wsum += w * seen;
        if (uUseFallbackColor <= 0.5) {
          // For spots no pano saw, lean on the one whose view was blocked closest to it.
          float nearly = exp(-gap * 20.0);
          soft += c * (w * nearly);
          softSum += w * nearly;
        }
      }

      void main() {
        // Dollhouse cutaway: clip per pixel so big triangles (a whole wall) are cut cleanly at the same height.
        if (vWorld.y > uClipY) discard;
        if (uHasCover > 0.5) {
          vec2 uv = (vWorld.xz - uCoverBounds.xy) / uCoverBounds.zw;
          if (any(lessThan(uv, vec2(0.0))) || any(greaterThanEqual(uv, vec2(1.0)))) discard;
          if (texture(uCover, uv).r < 0.5) discard;
        }
        vec3 camDir = normalize(vWorld - uCamPos);
        vec4 acc = vec4(0.0), soft = vec4(0.0);
        float wsum = 0.0, softSum = 0.0;
        addSlot(0, uTex0, uDepth0, camDir, acc, wsum, soft, softSum);
        addSlot(1, uTex1, uDepth1, camDir, acc, wsum, soft, softSum);
        // During walks, slots 2 and 3 are low-weight disocclusion fills: skip them when from/to already see the pixel.
        if (uUseFallbackColor > 0.5 || wsum <= 0.35) {
          addSlot(2, uTex2, uDepth2, camDir, acc, wsum, soft, softSum);
          addSlot(3, uTex3, uDepth3, camDir, acc, wsum, soft, softSum);
        }
        if (uUseFallbackColor > 0.5) {
          // Dollhouse: what no panorama saw (the outside of the shell, a porch slab, under furniture) isn't drawn,
          // like Matterport's model, rather than showing up as flat grey.
          if (wsum <= 1e-5) discard;
          outColor = acc / wsum;
        } else {
          // A tiny share of the soft term keeps the transition continuous where visibility runs out.
          float total = wsum + softSum * 1e-3;
          outColor = total > 1e-9 ? (acc + soft * 1e-3) / total : uFallback;
        }
        outColor.rgb = mix(outColor.rgb, vec3(${ROOM_HIGHLIGHT_RGB.map((c) => c.toFixed(3)).join(', ')}), uHighlight * ${ROOM_HIGHLIGHT.toFixed(2)});
        outColor.a = uOpacity; // below 1 only on the dollhouse's ghosted floors
      }`,
  });
}

/**
 * Depth only, for a ghosted dollhouse floor. Drawn before the faint colour, so each pixel takes the colour of the
 * nearest ghosted surface once instead of stacking every wall behind it.
 */
function makeDepthPassMaterial(source) {
  if (!source.uniforms) return new THREE.MeshBasicMaterial({ side: THREE.DoubleSide, colorWrite: false, transparent: true, forceSinglePass: true });
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    side: THREE.DoubleSide,
    colorWrite: false,
    transparent: true, // drawn with the transparent pass, after the solid floor (whose depth it must not cover)
    forceSinglePass: true,
    // Depth-only shader skips panorama sampling and exits early on the first visible slot, matching the exact discard rules.
    uniforms: source.uniforms,
    vertexShader: source.vertexShader,
    fragmentShader: PROJECTIVE_DEPTH_FRAGMENT,
  });
}

function setSlot(material, index, point, texture, weight) {
  const u = material.uniforms;
  u[`uTex${index}`].value = texture;
  u[`uDepth${index}`].value = point?.depth?.texture || emptyDepth;
  u.uHasDepth.value[index] = point?.depth ? 1 : 0;
  u.uHeading.value[index] = point?.headingRad || 0;
  u.uWeight.value[index] = texture ? weight : 0;
  if (point) u.uCenter.value[index].copy(point.pos);
}

function clearProjectiveSlots(material) {
  const u = material?.uniforms;
  if (!u) return;
  for (let i = 0; i < SLOTS; i++) {
    u[`uTex${i}`].value = null;
    u[`uDepth${i}`].value = emptyDepth;
    u.uHasDepth.value[i] = 0;
    u.uWeight.value[i] = 0;
  }
}

// ---------------------------------------------------------------------------------------------

class TourViewer {
  /** styles: { list: [{ id, name, url }], current } for a tour captured in several styles, else null. */
  constructor(tour, baseUrl, styles = null) {
    this.styles = styles;
    // Points of a style that was switched away: their loads still in flight dispose what they bring (requestTier).
    this.retired = new WeakSet();
    this.textures = new Map();
    // Compressed bytes fetched ahead of time (url -> Promise<Blob|null>), and every url already asked for normally.
    this.prefetched = new Map();
    this.requestedUrls = new Set();
    this.prefetchQueue = null;
    this.prefetchRunning = 0;
    this.prefetchBytes = 0;
    this.styleTours = new Map();
    this.uploadQueue = [];
    this.lastInteraction = 0;
    this.current = null;
    this.transition = null;
    this.fly = null;
    // Every navigation (walk, jump, dollhouse, fly-in) takes a new token; one that finds a newer token after an
    // await was overtaken and gives up, so only the latest request ever touches the uniforms or the camera.
    this.navToken = 0;
    this.pendingWalk = [];
    this.loadingCount = 0;
    this.yaw = 0;
    this.pitch = 0;
    this.zoom = 1;
    this.mode = 'pano';
    this.dollhouseFloor = 0;
    this.measure = null;  // the measuring tool while it is on (see toggleMeasure)
    this.guided = null;   // the guided tour while it plays (see startGuided)
    this.viewAnim = null; // a scripted turn of the 360 view (see turnTo)

    this.applyTour(this.readTour(tour, baseUrl));
    this.proxyGeometry = null;
    this.leftovers = []; // switched-away styles' scene meshes and points, freed once nothing draws them (setStyle)
    this.mobile = IS_MOBILE;
    this.dirty = true;
    this.contextLost = false;
    this.isTouchPointer = false;
    this.inertia = null;
    this.dollhouseUsesPreview = false;

    this.renderer = new THREE.WebGLRenderer({ antialias: !this.mobile, stencil: true, powerPreference: 'default' });
    this.renderer.setTransparentSort((a, b) => {
      if (a.groupOrder !== b.groupOrder) return a.groupOrder - b.groupOrder;
      if (a.renderOrder !== b.renderOrder) return a.renderOrder - b.renderOrder;
      // The ghost depth pass already found the nearest surface. Keep coplanar colour ties stable while orbiting.
      if (a.object.userData.ghost && b.object.userData.ghost) return a.id - b.id;
      return b.z - a.z || a.id - b.id;
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, this.mobile ? 1.5 : 2));
    this.renderer.outputColorSpace = THREE.LinearSRGBColorSpace; // pixels pass through untouched
    this.renderer.setClearColor(0x1b1c1e); // Matterport-style dark grey behind the dollhouse and plan
    $('stage').appendChild(this.renderer.domElement);
    this.maxTextureSize = this.renderer.capabilities.maxTextureSize;
    this.maxPanoSize = this.mobile ? Math.min(this.maxTextureSize, MOBILE_MAX_PANO_WIDTH) : this.maxTextureSize;

    this.renderer.domElement.addEventListener('webglcontextlost', (e) => {
      e.preventDefault();
      this.contextLost = true;
      this.setLoading(true, 'Restoring 3D view…');
    }, false);
    this.renderer.domElement.addEventListener('webglcontextrestored', () => {
      this.contextLost = false;
      this.setLoading(false);
      this.recoverAfterContextLost();
    }, false);

    this.camera = new THREE.PerspectiveCamera(75, 1, 0.05, 2000);
    this.camera.rotation.order = 'YXZ';

    this.scene = new THREE.Scene();
    const triangle = new THREE.BufferGeometry();
    triangle.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3));
    this.panoMesh = new THREE.Mesh(triangle, panoMaterial);
    this.panoMesh.frustumCulled = false;
    this.panoMesh.renderOrder = -1;
    this.scene.add(this.panoMesh);

    this.markers = new THREE.Group();
    this.scene.add(this.markers);
    this.cursor = this.makeCircle(CURSOR_RADIUS, 0.95, 'cursor');
    this.cursor.visible = false;
    this.scene.add(this.cursor);

    this.transitionMaterial = makeProjectiveMaterial();
    this.transitionMesh = null;
    this.pendingMeshFile = null;
    this.meshTimer = null;
    if (tour.mesh?.file) {
      if (this.mobile) {
        // Defer loading the 1M-triangle scene mesh until after the first panorama paints on mobile.
        this.pendingMeshFile = tour.mesh.file;
        this.meshReady = Promise.resolve(null);
      } else {
        this.meshReady = this.loadSceneMesh(tour.mesh.file);
      }
    } else {
      this.meshReady = Promise.resolve(null);
    }

    this.dollhouse = null;
    this.dollhouseMarkers = new THREE.Group();
    this.dollhouseMarkers.visible = false;
    this.scene.add(this.dollhouseMarkers);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enabled = false;
    this.controls.enableDamping = true;
    this.controls.maxPolarAngle = Math.PI * 0.49;
    this.controlsDragging = false;
    this.controls.addEventListener('start', () => {
      this.controlsDragging = true;
      this.lastInteraction = performance.now();
    });
    this.controls.addEventListener('end', () => {
      this.controlsDragging = false;
      this.lastInteraction = performance.now();
    });
    this.controls.addEventListener('change', () => {
      if (this.controls.enabled) this.lastInteraction = performance.now();
      this.markDirty();
    });

    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();

    // With depth there is a 3D model: the floor plan is that model seen from straight above, like Matterport's.
    // Tours without depth fall back to the captured plan image (and its minimap).
    this.plan3d = this.hasDepth;
    this.minimap = new PlanView($('minimap-canvas'), this, { compact: true });
    this.planView = new PlanView($('plan-canvas'), this, { compact: false });

    this.buildOverlay();
    this.buildCompass();
    this.bindInput();
    this.buildFloorButtons();
    this.buildStylePicker();
    $('btn-dollhouse').hidden = !this.hasDepth;
    if (!document.fullscreenEnabled && !document.webkitFullscreenEnabled) $('btn-fullscreen').hidden = true;
    const onResize = () => this.resize();
    window.addEventListener('resize', onResize);
    window.visualViewport?.addEventListener('resize', onResize);
    window.addEventListener('orientationchange', () => {
      this.resize();
      setTimeout(() => this.resize(), 150);
    });
    document.addEventListener('visibilitychange', () => {
      if (!document.hidden) this.markDirty();
    });
    this.resize();

    $('tour-name').textContent = tour.name || 'Tour';
    document.title = tour.name || 'Tour';
    if (tour.subtitle) {
      $('tour-subtitle').textContent = tour.subtitle;
      $('tour-subtitle').hidden = false;
    }
    this.renderer.setAnimationLoop(() => this.frame(false));
  }

  markDirty() { this.dirty = true; }

  recoverAfterContextLost() {
    const wasOverview = this.isOverview();
    this.dropDollhouse();
    this.textures.clear();
    this.uploadQueue = [];
    emptyDepth.needsUpdate = true;
    for (const p of this.points.values()) {
      p.tex = null;
      p.dollhouseTexture = null;
      p.dollhouseTex = null;
      p.depthPromise = null;
      p.depth = null;
    }
    if (this.current) {
      const here = this.current;
      Promise.all([
        this.requestTier(here, here.preview ? 'preview' : 'image', 4),
        this.loadDepth(here),
      ]).then(() => {
        if (this.current !== here) return;
        this.setPanoA(here);
        this.requestTier(here, 'medium', 3);
        this.requestTier(here, 'image', 2);
        if (wasOverview) this.ensureDollhouse(false);
        this.markDirty();
      });
    }
    this.markDirty();
  }

  // --- data ----------------------------------------------------------------------------------

  /**
   * A tour.json's points, floors and stairs, ready to use but not yet on screen (see applyTour). Files become absolute
   * URLs, so two styles' "P1.jpg" never share a cache entry.
   */
  readTour(tour, baseUrl) {
    const file = (name) => (name ? new URL(name, baseUrl).href : null);
    const points = new Map();
    for (const p of tour.points) {
      points.set(p.id, {
        ...p,
        image: file(p.image),
        medium: file(p.medium),
        preview: file(p.preview),
        pos: toThree(p.position.x, p.position.y, p.position.z),
        floorPos: toThree(p.position.x, p.position.y, p.floorZ ?? p.position.z - 150),
        headingRad: THREE.MathUtils.degToRad(p.heading || 0),
        floor: p.floor ?? 0,
        depthFile: file(p.depth),
        depth: null,
      });
    }
    this.linkNeighbors(points);
    const stairs = readStairs(tour.stairs, points);
    // A stair's two ends are linked like hand-placed neighbors, so the floor buttons take the stair too.
    for (const stair of stairs) {
      for (const a of stair.ends) {
        for (const b of stair.ends) {
          if (a.point.floor !== b.point.floor) a.point.links.add(b.point.id);
        }
      }
    }
    return { tour, baseUrl, points, stairs, floors: new Map((tour.floors || []).map((f) => [f.index, f])) };
  }

  applyTour({ tour, baseUrl, points, stairs, floors }) {
    Object.assign(this, { tour, baseUrl, points, stairs, floors });
    this.hasDepth = [...points.values()].some((p) => p.depthFile);
  }

  linkNeighbors(points) {
    const all = [...points.values()];
    for (const p of all) {
      p.links = new Set((p.neighbors || []).filter((id) => points.has(id)));
    }
    // A hand-placed link to another floor marks a stair (see floorLinks()). It works both ways, so the top of the
    // stair offers the way back down without a second link in Unreal.
    for (const p of all) {
      for (const id of p.links) {
        const q = points.get(id);
        if (q.floor !== p.floor) q.links.add(p.id);
      }
    }
    // Points without hand-placed neighbors on their own floor get linked to nearby points on the same floor.
    for (const p of all) {
      if ((p.neighbors || []).some((id) => points.get(id)?.floor === p.floor)) continue;
      all.filter((q) => q !== p && q.floor === p.floor)
        .map((q) => ({ q, d: q.pos.distanceTo(p.pos) }))
        .filter(({ d }) => d <= AUTO_NEIGHBOR_RADIUS)
        .sort((a, b) => a.d - b.d)
        .slice(0, AUTO_NEIGHBOR_MAX)
        .forEach(({ q }) => { p.links.add(q.id); q.links.add(p.id); });
    }
  }

  /** Points on other floors linked to this one: the two ends of a stair. */
  floorLinks(point) {
    return [...point.links].map((id) => this.points.get(id)).filter((q) => q.floor !== point.floor);
  }

  /**
   * Ways to another floor from here, as { target, spot, seen }. A stair from Unreal (two linked walk teleports) shows
   * at its end on this floor: from the point nearest that end, and from points close by that can see it. A neighbors
   * link to another floor shows where the linked point stands.
   */
  stairOptions(here) {
    const options = [];
    const lift = new THREE.Vector3(0, 0.05, 0);
    for (const stair of this.stairs) {
      const target = stair.ends.find((e) => e.point.floor !== here.floor)?.point;
      for (const end of stair.ends) {
        if (!target || end.point.floor !== here.floor || options.some((o) => o.target === target)) continue;
        const own = end.point === here;
        const close = Math.hypot(end.spot.x - here.pos.x, end.spot.z - here.pos.z) < STAIR_PROMPT_RADIUS
          && Math.abs(end.spot.y - here.floorPos.y) < 1.5;
        if (!own && !close) continue;
        const spot = end.spot.clone().add(lift);
        const seen = !here.depth || sees(here, spot, 0.3);
        if (own || seen) options.push({ target, spot, seen });
      }
    }
    for (const target of this.floorLinks(here)) {
      if (options.some((o) => o.target === target)) continue;
      const spot = target.floorPos.clone().add(lift);
      options.push({ target, spot, seen: !here.depth || sees(here, spot, 0.3) });
    }
    return options;
  }

  /** Is a linked point up or down from here? By floor height, or by floor number where the two are level. */
  goesUp(from, to) {
    const rise = to.floorPos.y - from.floorPos.y;
    return Math.abs(rise) > 0.3 ? rise > 0 : to.floor > from.floor;
  }

  url(file) { return new URL(file, this.baseUrl).href; }

  /** Decoded off the main thread, so big panoramas don't freeze the view while they load. */
  loadPanoTexture(file, options = {}, { anisotropy = null } = {}) {
    return this.fetchBlob(this.url(file))
      .then((blob) => decodeImageBitmap(blob, options))
      .then((bitmap) => {
      const texture = new THREE.Texture(bitmap);
      texture.colorSpace = THREE.NoColorSpace;
      texture.wrapS = THREE.RepeatWrapping;
      texture.wrapT = THREE.ClampToEdgeWrapping;
      texture.flipY = false;
      texture.minFilter = THREE.LinearMipmapLinearFilter;
      const maxAniso = this.renderer.capabilities.getMaxAnisotropy();
      texture.anisotropy = anisotropy ?? (this.mobile ? Math.min(4, maxAniso) : maxAniso);
      texture.userData.width = bitmap.width;
      texture.userData.height = bitmap.height;
      texture.userData.releaseAfterUpload = true;
      texture.needsUpdate = true;
      return texture;
    });
  }

  loadTexture(file, options = {}) {
    const key = options.resizeWidth ? `${file}@${options.resizeWidth}x${options.resizeHeight}` : file;
    if (!this.textures.has(key)) {
      const promise = this.loadPanoTexture(file, options);
      promise.catch(() => this.textures.delete(key));
      this.textures.set(key, promise);
    }
    return this.textures.get(key);
  }

  /**
   * What the dollhouse draws for a point: its preview on desktop (which eviction never touches), or a dedicated 1K copy
   * on mobile so 20-35 dollhouse textures fit cleanly inside iOS Safari's GPU/RAM budget.
   */
  dollhouseTexture(point) {
    if (this.mobile && (this.tour.width || 0) > MOBILE_DOLLHOUSE_TEX_WIDTH) {
      const src = point.preview || point.image;
      point.dollhouseTexture ??= this.loadPanoTexture(
        src,
        { resizeWidth: MOBILE_DOLLHOUSE_TEX_WIDTH, resizeHeight: MOBILE_DOLLHOUSE_TEX_WIDTH / 2, resizeQuality: 'medium' },
        { anisotropy: 1 },
      ).then((texture) => {
        if (this.retired.has(point)) {
          disposeTexture(texture);
          return null;
        }
        point.dollhouseTex = texture;
        return texture;
      }).catch((error) => { console.warn('Could not load', src, error); point.dollhouseTexture = null; return null; });
      return point.dollhouseTexture;
    }
    if (point.preview) {
      this.dollhouseUsesPreview = true;
      return this.requestTier(point, 'preview');
    }
    const size = this.mobile ? MOBILE_DOLLHOUSE_TEX_WIDTH : 2048;
    point.dollhouseTexture ??= this.loadPanoTexture(point.image, { resizeWidth: size, resizeHeight: size / 2, resizeQuality: 'high' })
      .then((texture) => {
        if (this.retired.has(point)) {
          disposeTexture(texture);
          return null;
        }
        point.dollhouseTex = texture;
        return texture;
      })
      .catch((error) => { console.warn('Could not load', point.image, error); point.dollhouseTexture = null; return null; });
    return point.dollhouseTexture;
  }

  /**
   * Each point has up to three copies: preview (2K: dollhouse, first paint), medium (4K: walking) and image
   * (full resolution: standing still). The frame loop always shows the best one that has arrived, so a late
   * download can never be lost, and eviction keeps GPU memory bounded (an 8K pano is ~170 MB with mipmaps).
   */
  tierFile(point, tier) {
    if (tier === 'image') return point.image;
    if (tier === 'medium') return point.medium || null;
    return point.preview || null;
  }

  /** upload: false only decodes (for a likely next point); the GPU upload is queued once the point is shown. */
  requestTier(point, tier, priority = 1, { upload = true } = {}) {
    const file = this.tierFile(point, tier);
    if (!file) return Promise.resolve(null);
    const hasSmaller = !!(point.medium || point.preview);
    if (tier === 'image' && hasSmaller && (this.tour.width || 0) > this.maxPanoSize) return Promise.resolve(null);
    const decodeOptions = (tier === 'image' && !hasSmaller && (this.tour.width || 0) > this.maxPanoSize)
      ? { resizeWidth: this.maxPanoSize, resizeHeight: this.maxPanoSize / 2, resizeQuality: 'high' }
      : {};
    point.tex ??= {};
    if (point.tex[tier]) {
      point.tex[tier].userData.lastUsed = performance.now();
      if (upload) this.queueUpload(point.tex[tier], priority);
      return Promise.resolve(point.tex[tier]);
    }
    return this.loadTexture(file, decodeOptions).then((texture) => {
      if (this.retired.has(point)) {
        this.textures.delete(file);
        disposeTexture(texture);
        return null;
      }
      point.tex[tier] = texture;
      texture.userData.lastUsed = performance.now();
      texture.userData.large = tier === 'image' || (this.mobile && tier === 'medium');
      if (upload) this.queueUpload(texture, priority);
      this.evictTextures();
      return texture;
    }).catch((error) => { console.warn('Could not load', file, error); return null; });
  }

  /**
   * GPU uploads are the only thing that can stall a frame here (measured: 2K 6 ms, 4K 35 ms, 8K 160 ms), so
   * they never happen on demand. Loaded textures wait in this queue and go up one per frame, only while the
   * view is idle: never during a walk, a fly-in or a drag. The 8K copy waits until the view has been still
   * for a moment, so its longer pause lands on a frame where nothing moves.
   */
  queueUpload(texture, priority = 1) {
    if (!texture || texture.userData.uploaded || texture.userData.disposed) return;
    texture.userData.uploadPriority = Math.max(texture.userData.uploadPriority ?? 0, priority);
    if (!this.uploadQueue.includes(texture)) this.uploadQueue.push(texture);
  }

  uploadNow(texture) {
    if (!texture || texture.userData.uploaded || texture.userData.disposed || this.contextLost) return;
    this.renderer.initTexture(texture);
    texture.userData.uploaded = true;
    if (texture.userData.releaseAfterUpload || texture.userData.releaseDataAfterUpload) releaseTextureSource(texture);
    const index = this.uploadQueue.indexOf(texture);
    if (index >= 0) this.uploadQueue.splice(index, 1);
    this.markDirty();
  }

  pumpUploads(now) {
    if (!this.uploadQueue.length || this.transition || this.fly || this.dragging || this.controlsDragging || this.inertia || this.contextLost) return;
    const idleFor = now - this.lastInteraction;
    if (idleFor < 120) return;
    this.uploadQueue.sort((a, b) => b.userData.uploadPriority - a.userData.uploadPriority);
    // Skip heavy 8K/4K uploads while in dollhouse/plan (where they aren't drawn) or before the view has settled.
    const allowLarge = !this.isOverview() && idleFor > 500;
    const index = this.uploadQueue.findIndex((t) => !t.userData.large || allowLarge);
    if (index < 0) return;
    const [texture] = this.uploadQueue.splice(index, 1);
    if (!texture.userData.disposed) this.uploadNow(texture);
  }

  /** A walk to this point is likely (it's hovered, or next to us): get its textures and depth onto the GPU. */
  prefetchForWalk(point, priority, { full = false } = {}) {
    this.loadDepth(point).then((depth) => depth && this.queueUpload(depth.texture, priority));
    this.requestTier(point, point.preview ? 'preview' : 'image', priority).then(() => {
      if (!this.mobile) return this.requestTier(point, 'medium', priority);
    }).then(() => {
      // Hovered: also decode the full image, so it is sharp moments after arriving rather than after a download.
      if (full && !this.mobile) this.requestTier(point, 'image', priority, { upload: false });
    });
  }

  /**
   * Sharpest copy that has arrived. allowFull: false during walks. uploadedOnly: only copies already on the GPU,
   * so swapping to it can't stall the frame.
   */
  bestTexture(point, { allowFull = true, uploadedOnly = false } = {}) {
    const t = point?.tex;
    if (!t) return null;
    const usable = (x) => x && (!uploadedOnly || x.userData.uploaded);
    return [allowFull ? t.image : null, t.medium, t.preview, t.image].find(usable) || null;
  }

  unbindTexture(texture) {
    if (!texture) return;
    const pu = panoMaterial.uniforms;
    if (pu.uTexA.value === texture) pu.uTexA.value = null;
    if (pu.uTexB.value === texture) pu.uTexB.value = null;
    if (pu.uDepthA.value === texture) { pu.uDepthA.value = emptyDepth; pu.uHasDepthA.value = 0; }
    if (pu.uDepthB.value === texture) { pu.uDepthB.value = emptyDepth; pu.uHasDepthB.value = 0; }
    const tu = this.transitionMaterial?.uniforms;
    if (tu) {
      for (let i = 0; i < SLOTS; i++) {
        if (tu[`uTex${i}`].value === texture) { tu[`uTex${i}`].value = null; tu.uWeight.value[i] = 0; }
        if (tu[`uDepth${i}`].value === texture) { tu[`uDepth${i}`].value = emptyDepth; tu.uHasDepth.value[i] = 0; }
      }
    }
  }

  evictTextures() {
    // Everything on screen, plus the points a walk that is still loading will draw (pendingWalk) and the pano a
    // dollhouse flight dissolves in or out (fly.panoPoint).
    const keep = new Set([this.current, this.transition?.from, this.transition?.to, ...(this.transition?.fills || []),
      ...this.pendingWalk, this.fly?.panoPoint].filter(Boolean));
    const budgets = this.mobile
      ? { image: 1, medium: 2, ...(this.dollhouseUsesPreview ? {} : { preview: 4 }) }
      : { image: 2, medium: 6 };
    for (const tier of Object.keys(budgets)) {
      const holders = [...this.points.values()].filter((p) => p.tex?.[tier]);
      const evictable = holders.filter((p) => !keep.has(p))
        .sort((a, b) => a.tex[tier].userData.lastUsed - b.tex[tier].userData.lastUsed);
      let excess = holders.length - budgets[tier];
      for (const p of evictable) {
        if (excess-- <= 0) break;
        const texture = p.tex[tier];
        p.tex[tier] = null;
        this.textures.delete(this.tierFile(p, tier));
        this.unbindTexture(texture);
        disposeTexture(texture); // frees both GPU memory and any unuploaded ImageBitmap
        const queued = this.uploadQueue.indexOf(texture);
        if (queued >= 0) this.uploadQueue.splice(queued, 1);
      }
    }
  }

  /** Starts the deferred mobile scene mesh load on demand (e.g. when entering dollhouse or after first paint). */
  ensureSceneMesh() {
    if (this.pendingMeshFile) {
      const file = this.pendingMeshFile;
      this.pendingMeshFile = null;
      this.meshReady = this.loadSceneMesh(file);
    }
    return this.meshReady;
  }

  /** The scene's real geometry, exported from Unreal (positions only). */
  async loadSceneMesh(file) {
    const tour = this.tour;
    const abort = this.meshAbort = new AbortController(); // see dropSceneMesh
    try {
      // Parsing and the bounds tree took one 5 s task on Landon's 13M-triangle style: they run in a worker, which
      // hands back the arrays and the tree. Here only the fallback, for browsers without module workers, blocks.
      const url = this.url(file);
      let mesh;
      try {
        mesh = await decodeSceneMeshInWorker(url, abort.signal);
      } catch (error) {
        if (error.fromMesh || abort.signal.aborted) throw error;
        console.warn('Scene mesh worker unavailable; loading on the main thread.', error);
        mesh = await decodeSceneMesh(url, { THREE, GLTFLoader, MeshoptDecoder, MeshBVH });
      }
      if (this.tour !== tour || !mesh) return null; // another style took over while this one loaded
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(mesh.positions, 3));
      geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3().fromArray(mesh.sphere), mesh.sphere[3]);
      // The geometry has no index yet: the tree's own (reordered) index becomes it, without a copy.
      geometry.boundsTree = MeshBVH.deserialize(mesh, geometry);
      this.proxyGeometry = geometry;
      this.transitionMesh = new THREE.Group();
      this.transitionMesh.visible = false;
      // Depth-only pre-pass lets hardware Early-Z skip projective shading on all occluded walls/rooms behind the front wall.
      const sceneDepthMesh = new THREE.Mesh(geometry, WALK_DEPTH_MATERIAL);
      sceneDepthMesh.frustumCulled = false;
      sceneDepthMesh.renderOrder = -2;
      this.transitionMesh.add(sceneDepthMesh);
      const sceneMesh = new THREE.Mesh(geometry, this.transitionMaterial);
      sceneMesh.frustumCulled = false;
      this.transitionMesh.add(sceneMesh);
      this.cursorTargets = [sceneMesh];
      // Floors that aren't static meshes (landscape, the default level's ground) still need a surface to land on.
      // Where the mesh has its own floor, the flat ground just under it z-fought with it (flicker on Landon's upper
      // floor) and stuck out of the building, so it is left out there.
      const meshFloors = this.floorsWithMeshFloor([...this.points.values()]);
      for (const ground of this.groundGeometries(200).filter((g) => !meshFloors.has(g.floor))) {
        ground.geometry.computeBoundsTree();
        const mesh = new THREE.Mesh(ground.geometry, this.transitionMaterial);
        mesh.frustumCulled = false;
        this.transitionMesh.add(mesh);
        this.cursorTargets.push(mesh);
      }
      // Whatever the mesh doesn't cover (sky, distant landscape) lands on a big sphere that follows the camera.
      this.skySphere = new THREE.Mesh(new THREE.SphereGeometry(900, 96, 48), this.transitionMaterial);
      this.skySphere.frustumCulled = false;
      this.skySphere.renderOrder = -1;
      this.transitionMesh.add(this.skySphere);
      this.scene.add(this.transitionMesh);
      // Compile the walk's shaders now rather than on the first click.
      this.transitionMesh.visible = true;
      this.renderer.compile(this.scene, this.camera);
      this.transitionMesh.visible = false;
      console.info(`Scene mesh: ${geometry.index.count / 3} triangles`);
      return geometry;
    } catch (error) {
      if (!abort.signal.aborted) console.warn('Scene mesh failed to load; using depth-traced transitions.', error);
      return null;
    }
  }

  /**
   * A grid on each floor's height, a few millimeters under it so a real floor mesh wins the depth test.
   * size: square size in meters around the floor's points, or null to use the floor plan's bounds.
   */
  groundGeometries(size) {
    const result = [];
    const floors = new Set([...this.points.values()].map((p) => p.floor));
    for (const floor of floors) {
      const pts = [...this.points.values()].filter((p) => p.floor === floor);
      const y = pts.map((p) => p.floorPos.y).sort((a, b) => a - b)[Math.floor(pts.length / 2)];
      let cx, cz, w, h;
      const plan = this.floors.get(floor)?.plan;
      if (size == null && plan) {
        // Plan bounds are Unreal XY in cm; three x = UE y, three z = -UE x.
        cx = (plan.minY + plan.maxY) / 2 * CM;
        cz = -(plan.minX + plan.maxX) / 2 * CM;
        w = (plan.maxY - plan.minY) * CM;
        h = (plan.maxX - plan.minX) * CM;
      } else {
        const box = new THREE.Box3();
        for (const p of pts) box.expandByPoint(p.floorPos);
        const center = box.getCenter(new THREE.Vector3());
        cx = center.x; cz = center.z;
        w = h = size ?? 30;
      }
      // Subdivided so dollhouse grouping can give each patch of floor to its nearest point.
      const geometry = new THREE.PlaneGeometry(w, h, Math.max(1, Math.ceil(w / 1)), Math.max(1, Math.ceil(h / 1)));
      geometry.rotateX(-Math.PI / 2);
      geometry.translate(cx, y - 0.004, cz);
      result.push({ floor, geometry });
    }
    return result;
  }

  /** Other points with depth, nearest to a position: they fill spots the two main panos never saw. */
  fillPoints(position, exclude, count) {
    return [...this.points.values()]
      .filter((p) => !exclude.includes(p) && p.depthFile && p.floor === exclude[0].floor)
      .sort((a, b) => a.pos.distanceTo(position) - b.pos.distanceTo(position))
      .slice(0, count);
  }

  /** Decodes <id>_depth.png (24-bit millimeters) into meters, plus a float texture for the shader. */
  loadDepth(point) {
    if (!point.depthFile) return Promise.resolve(null);
    if (!point.depthPromise) {
      point.depthPromise = (async () => {
        const blob = await this.fetchBlob(this.url(point.depthFile));
        // Decoded off the main thread (see decodeDepthBlob), so loading depth never costs a frame.
        const { w, h, halves, cw, ch, meters } = await decodeDepthBlob(blob, this.mobile ? MOBILE_MAX_DEPTH_WIDTH : 0);
        const texture = new THREE.DataTexture(halves, w, h, THREE.RedFormat, THREE.HalfFloatType);
        texture.minFilter = texture.magFilter = THREE.NearestFilter;
        texture.wrapS = THREE.RepeatWrapping;
        texture.generateMipmaps = false;
        texture.userData.width = w;
        texture.userData.height = h;
        texture.userData.releaseDataAfterUpload = true;
        texture.needsUpdate = true;
        point.depth = { w: cw, h: ch, data: meters, texture };
        if (this.retired.has(point)) {
          disposeTexture(texture);
          return null;
        }
        this.queueUpload(texture, 2);
        return point.depth;
      })().catch((error) => { console.warn('No depth for', point.id, error); return null; });
    }
    return point.depthPromise;
  }

  // --- navigation ----------------------------------------------------------------------------

  /** view: { h, p, z } from a shared link (see viewHash): yaw and pitch in degrees, and the zoom. */
  async start(id, view = {}) {
    const point = this.points.get(id) || this.points.values().next().value;
    this.yaw = view.h != null && this.points.has(id) ? THREE.MathUtils.degToRad(view.h) : -point.headingRad;
    if (view.p != null) this.pitch = THREE.MathUtils.clamp(THREE.MathUtils.degToRad(view.p), -1.45, 1.45);
    if (view.z != null) this.zoom = THREE.MathUtils.clamp(view.z, ZOOM_MIN, ZOOM_MAX);
    this.updateFov();
    await this.show(point, false);
    this.showHint();
  }

  /** Starts a navigation: any older one still loading will see it was overtaken (see navToken). */
  beginNavigation() {
    this.hideStylePreview();
    this.pendingWalk = [];
    return ++this.navToken;
  }

  async show(point, animate = true) {
    if (!point || point === this.current || this.transition || this.fly) return;
    const token = this.beginNavigation();
    const from = this.current;
    this.closeTag();
    // After every await: still the latest request, nothing else moved the camera, and still in a pano view.
    const overtaken = () => token !== this.navToken || this.transition || this.fly || this.current !== from || this.isOverview();
    this.pendingWalk = [point];

    // Walk on whatever copy is already here (the 4K is usually prefetched); otherwise fetch the small preview first.
    await this.whileLoading('Loading', Promise.all([
      this.bestTexture(point) ? null : this.requestTier(point, point.preview ? 'preview' : 'image'),
      this.loadDepth(point),
    ]));
    if (overtaken()) return;
    if (!this.bestTexture(point)) { this.pendingWalk = []; return; }
    // Sharper copies follow; the frame loop swaps them in (full resolution once the walk is over).
    this.requestTier(point, 'medium');
    this.requestTier(point, 'image');

    if (!animate || !from) {
      this.pendingWalk = [];
      this.setCurrent(point);
      return;
    }

    // With the scene mesh, both panos are projected onto the same real geometry; two more nearby panos fill holes.
    const useMesh = !!(this.transitionMesh && from.depth && point.depth);
    let fills = [];
    if (useMesh) {
      const middle = from.pos.clone().lerp(point.pos, 0.5);
      fills = this.fillPoints(middle, [from, point], SLOTS - 2);
      this.pendingWalk = [point, ...fills];
      await Promise.all(fills.map((p) => Promise.all([this.loadDepth(p), this.requestTier(p, p.preview ? 'preview' : 'image')])));
      if (overtaken()) return;
    }
    this.pendingWalk = [];

    // Every uniform and slot write happens here, after the last await, so an overtaken call can never leave its
    // texture, center or depth in this walk. Textures are picked now too, so none of them can have been evicted.
    const texture = this.bestTexture(point, { allowFull: false, uploadedOnly: true }) || this.bestTexture(point, { allowFull: false });
    if (!texture) return;
    const fillTextures = fills.map((f) => this.bestTexture(f, { allowFull: false }));

    const u = panoMaterial.uniforms;
    u.uTexB.value = texture;
    u.uDepthB.value = point.depth?.texture || emptyDepth;
    u.uHasDepthB.value = point.depth ? 1 : 0;
    u.uCenterB.value.copy(point.pos);
    u.uHeadingB.value = point.headingRad;
    u.uFloorB.value = point.floorPos.y;
    u.uRadius.value = Math.max(4, from.pos.distanceTo(point.pos) * 1.25);

    if (useMesh) {
      const m = this.transitionMaterial;
      const fromTex = this.bestTexture(from, { allowFull: false, uploadedOnly: true }) || this.bestTexture(from);
      setSlot(m, 0, from, fromTex, 1);
      setSlot(m, 1, point, texture, 0);
      for (let i = 0; i < SLOTS - 2; i++) {
        setSlot(m, i + 2, fills[i], fillTextures[i] || null, 0.03);
      }
      m.uniforms.uUseAngle.value = 1;
      m.uniforms.uDistanceWeight.value = 0;
      m.uniforms.uUseFallbackColor.value = 0;
    }

    // Anything this walk draws that isn't on the GPU yet goes up now, before the camera moves, so no frame of the
    // walk itself can stall. With prefetching this is normally already done.
    for (const t of [texture, point.depth?.texture, ...fillTextures, ...fills.map((f) => f.depth?.texture)]) {
      this.uploadNow(t);
    }
    const distance = from.pos.distanceTo(point.pos);
    const duration = MOTION * THREE.MathUtils.clamp(TRANSITION_MIN_MS + distance * TRANSITION_MS_PER_METER, TRANSITION_MIN_MS, TRANSITION_MAX_MS);
    this.transition = { from, to: point, start: performance.now(), duration, useMesh, fills };
    this.hideHint();
    this.markers.visible = false;
    this.cursor.visible = false;
  }

  /** Points the full-screen pano at a point (standing there, or the destination of a fly back from the dollhouse). */
  setPanoA(point) {
    const u = panoMaterial.uniforms;
    const tex = this.bestTexture(point);
    if (tex && !tex.userData.uploaded) this.uploadNow(tex);
    if (point.depth?.texture && !point.depth.texture.userData.uploaded) this.uploadNow(point.depth.texture);
    u.uTexA.value = tex;
    u.uTexB.value = u.uTexA.value;
    u.uDepthA.value = point.depth?.texture || emptyDepth;
    u.uHasDepthA.value = point.depth ? 1 : 0;
    u.uCenterA.value.copy(point.pos);
    u.uHeadingA.value = point.headingRad;
    u.uFloorA.value = point.floorPos.y;
    u.uMix.value = 0;
    this.markDirty();
  }

  setCurrent(point) {
    this.setPanoA(point);
    this.current = point;
    this.updateTagVisibility(point);
    this.dollhouseFloor = point.floor;
    this.camera.position.copy(point.pos);
    history.replaceState(null, '', this.viewHash());
    this.clearMeasure();
    this.buildMarkers();
    this.buildFloorPrompts(point);
    this.updateFloorButtons();
    this.afterArrival(point);
    this.minimap.draw();
    if (this.mode === 'plan') this.planView.draw();

    // Full resolution (desktop) or 4K medium (mobile) for where you stand.
    if (this.mobile) {
      this.requestTier(point, 'medium', 3);
      this.requestTier(point, 'image', 2);
    } else {
      this.requestTier(point, 'image', 3);
    }
    // The other end of a stair is reachable from its prompt even where no circle shows it.
    const reachable = [...new Set([...this.markers.children.map((c) => c.userData.point), ...this.stairChoices.map((o) => o.target)])]
      .sort((a, b) => a.pos.distanceTo(point.pos) - b.pos.distanceTo(point.pos));
    const previewLimit = this.mobile ? 2 : reachable.length;
    const mediumLimit = this.mobile ? 0 : 3;
    reachable.slice(0, previewLimit).forEach((n, i) => {
      this.loadDepth(n).then((depth) => depth && this.queueUpload(depth.texture, 2));
      this.requestTier(n, n.preview ? 'preview' : 'image', 2).then(() => {
        if (i < mediumLimit) this.requestTier(n, 'medium', 1.5);
      });
    });
    this.evictTextures();
    this.markDirty();
  }

  goToFloor(index) {
    if (this.isOverview()) {
      if (this.fly || index === this.dollhouseFloor) return;
      this.dollhouseFloor = index;
      this.updateDollhouseVisibility();
      this.updateFloorButtons();
      // Slide over to the chosen floor, keeping the angle and the zoom the visitor picked.
      const target = this.overviewPose(this.mode, this.viewForward()).target;
      const position = this.camera.position.clone().add(target.clone().sub(this.controls.target));
      const mode = this.mode;
      this.startFly(this.camera.position.clone(), position, this.controls.target.clone(), target,
        () => this.settleOverview({ mode, target }), { duration: FLY_MS });
      return;
    }
    if (this.current?.floor === index) return;
    // Standing at a stair to that floor: take the stair.
    const stair = this.floorLinks(this.current).find((q) => q.floor === index);
    if (stair) return this.show(stair);
    const target = [...this.points.values()].find((p) => p.floor === index);
    if (target) this.show(target, false);
  }

  floorName(index) { return this.floors.get(index)?.name || `Floor ${index + 1}`; }

  // --- circles -------------------------------------------------------------------------------

  makeCircle(radius, opacity, style = 'marker') {
    // One geometry per size, shared by every circle; each circle has its own material (hover changes its opacity).
    this.circleGeometries ??= new Map();
    if (!this.circleGeometries.has(radius)) this.circleGeometries.set(radius, new THREE.PlaneGeometry(radius * CIRCLE_QUAD, radius * CIRCLE_QUAD));
    const mesh = new THREE.Mesh(this.circleGeometries.get(radius), makeCircleMaterial(opacity, style));
    mesh.renderOrder = 2;
    return mesh;
  }

  /** Circles lie flat on the floor, facing up. */
  makeFloorCircle(radius, opacity, style = 'marker') {
    const mesh = this.makeCircle(radius, opacity, style);
    mesh.rotation.x = -Math.PI / 2;
    return mesh;
  }

  /**
   * Circles all the way around: in every direction the nearest visible point gets a circle, however far away it is.
   * The next point behind it (within MARKER_SECTOR_DEG, as seen from here) is drawn faded, and anything further
   * back in that direction is left out, so the floor never fills up with a row of circles.
   */
  buildMarkers() {
    // Rebuilt on every arrival: free the old circles' materials (the geometry is shared and stays).
    for (const circle of this.markers.children) circle.material.dispose();
    this.markers.clear();

    const here = this.current;
    const candidates = [];
    for (const p of this.points.values()) {
      if (p === here || p.floor !== here.floor) continue;
      // Hide circles behind walls, like Matterport: the target spot has to be visible from here.
      const spot = new THREE.Vector3(p.floorPos.x, here.floorPos.y + 0.05, p.floorPos.z);
      if (here.depth && !sees(here, spot, 0.3)) continue;
      const dx = spot.x - here.pos.x, dz = spot.z - here.pos.z;
      candidates.push({ p, spot, distance: Math.hypot(dx, dz), azimuth: Math.atan2(dx, -dz) });
    }
    candidates.sort((a, b) => a.distance - b.distance);

    const sector = THREE.MathUtils.degToRad(MARKER_SECTOR_DEG);
    const placed = [];
    for (const c of candidates) {
      // How many closer circles already sit in this direction: 0 = the nearest there, 1 = the one behind it.
      const inFront = placed.filter((q) => Math.abs(Math.atan2(Math.sin(c.azimuth - q.azimuth), Math.cos(c.azimuth - q.azimuth))) < sector).length;
      if (inFront >= 2) continue;
      placed.push(c);

      const opacity = inFront === 0 ? MARKER_OPACITY : MARKER_OPACITY_BEHIND;
      const circle = this.makeFloorCircle(MARKER_RADIUS, opacity);
      circle.position.set(c.spot.x, here.floorPos.y + 0.02, c.spot.z);
      // One size in the world, like Matterport. Far points are still easy to reach: clicking the floor near one
      // walks there (see click()).
      circle.userData.baseScale = 1;
      circle.userData.baseOpacity = opacity;
      circle.scale.setScalar(circle.userData.baseScale);
      circle.userData.point = c.p;
      this.markers.add(circle);
    }

    // Stairs: a circle in the accent colour at the stair's end (or where the linked point stands), when it can be
    // seen from here. Clicking it walks to the other floor. These don't count towards the per-direction limit above.
    this.stairChoices = this.stairOptions(here);
    for (const { target, spot, seen } of this.stairChoices) {
      if (!seen) continue;
      const circle = this.makeFloorCircle(MARKER_RADIUS, 0.95, 'stairs');
      circle.position.set(spot.x, spot.y - 0.03, spot.z);
      circle.userData.baseScale = 1;
      circle.userData.baseOpacity = 0.95;
      circle.userData.point = target;
      this.markers.add(circle);
    }
    this.markers.visible = this.mode === 'pano';
  }

  /**
   * Standing at one end of a stair, a prompt offers the way up or down: a pill above the toolbar, and a badge over
   * the stair's circle while that spot is on screen. Either one walks there.
   */
  buildFloorPrompts(here) {
    for (const prompt of this.floorPrompts || []) prompt.badge.remove();
    const dock = $('floor-prompts');
    dock.replaceChildren();
    this.floorPrompts = this.stairChoices.map(({ target, spot, seen }) => {
      const up = this.goesUp(here, target);
      const verb = up ? 'Go upstairs' : 'Go downstairs';
      const label = `${verb} to ${this.floorName(target.floor)}`;
      const arrow = `<svg viewBox="0 0 24 24"><path d="${up ? 'M12 19V5M6 11l6-6 6 6' : 'M12 5v14M6 13l6 6 6-6'}"/></svg>`;

      const pill = document.createElement('button');
      pill.className = 'floor-prompt';
      pill.innerHTML = arrow;
      const text = document.createElement('span');
      text.textContent = verb;
      const floor = document.createElement('small');
      floor.textContent = this.floorName(target.floor);
      pill.append(text, floor);
      pill.setAttribute('aria-label', label);
      pill.onclick = () => this.show(target);
      dock.appendChild(pill);

      const badge = document.createElement('button');
      badge.className = 'floor-badge hidden';
      badge.innerHTML = arrow;
      badge.setAttribute('aria-label', label);
      badge.title = label;
      badge.addEventListener('click', (e) => {
        e.stopPropagation();
        this.show(target);
      });
      $('overlay').appendChild(badge);
      return { target, badge, spot, seen };
    });
    this.floorPromptsShown = null; // updateOverlay() decides again whether the dock shows
  }

  // --- dollhouse -----------------------------------------------------------------------------

  /** Built once, even when the dollhouse is asked for again while it is still building. */
  /**
   * background: built a slice at a time while the visitor looks around (started after the first panorama), so the
   * dollhouse is usually ready before anyone asks for it. Asking for it while it builds shows the progress and lets
   * the build take bigger slices.
   */
  ensureDollhouse(background = false) {
    if (!this.dollhousePromise) {
      this.dollhouseBackground = background;
      const build = this.buildDollhouse().catch((error) => {
        console.warn('Could not build the dollhouse', error);
        this.dollhousePromise = null;
        return null;
      });
      // No text here: buildDollhouse shows its own progress.
      this.dollhousePromise = background ? build : this.whileLoading(null, build);
    } else if (!background && this.dollhouseBackground) {
      this.dollhouseBackground = false;
      this.setLoading(true, 'Building dollhouse');
      this.dollhousePromise = this.whileLoading(null, this.dollhousePromise);
    }
    return this.dollhousePromise;
  }

  /**
   * Gives the frame back during long work. In the background it also waits while the view moves (walks, flights,
   * drags), so the work never costs a frame there.
   */
  async yieldSlice() {
    // A timer, not requestAnimationFrame: that stops in a hidden tab, and the build would never finish there.
    await new Promise((resolve) => setTimeout(resolve, this.dollhouseBackground ? 8 : 0));
    while (this.dollhouseBackground && (this.transition || this.fly || this.dragging)) {
      await new Promise((resolve) => setTimeout(resolve, 100));
    }
  }

  sliceBudget() { return this.dollhouseBackground ? BACKGROUND_SLICE_MS : FOREGROUND_SLICE_MS; }

  /** Yields only once the current slice has used its budget. */
  async maybeYield() {
    if (performance.now() - (this.sliceStart ?? 0) < this.sliceBudget()) return;
    await this.yieldSlice();
    this.sliceStart = performance.now();
  }

  progress(text) {
    if (!this.dollhouseBackground) this.setLoading(true, text);
  }

  async buildDollhouse() {
    const tour = this.tour;
    const points = [...this.points.values()].filter((p) => p.depthFile);
    // The downloads and the scene mesh's grouping (in a worker) run side by side; the percentage covers both.
    let done = 0, grouped = 0;
    const share = () => (this.proxyGeometry ? 0.3 : 1);
    const report = () => this.progress(`Building dollhouse ${Math.round(100 * (share() * done / points.length + (1 - share()) * grouped))}%`);
    report();
    // Concurrency-limited decode pool avoids spawning 20-35 parallel AVIF/WebP decodes at once on mobile.
    let nextIndex = 0;
    const workers = Math.min(points.length, this.mobile ? 2 : 6);
    const loads = Promise.all(Array.from({ length: workers }, async () => {
      while (nextIndex < points.length && this.tour === tour) {
        const p = points[nextIndex++];
        await Promise.all([this.loadDepth(p), this.dollhouseTexture(p)]);
        done++;
        report();
      }
    }));

    await this.ensureSceneMesh();
    // A point whose depth failed to load still takes part in the mesh dollhouse, with colour only (see setSlot).
    const meshGroup = this.proxyGeometry
      ? this.buildMeshDollhouse(points, (fraction) => { grouped = fraction; report(); })
      : null;
    const group = (await Promise.all([meshGroup, loads]))[0] || new THREE.Group();
    if (!meshGroup) {
      for (const p of points) {
        if (!p.depth) continue;
        const texture = await this.dollhouseTexture(p);
        const mesh = this.buildPanoMesh(p, points, texture);
        if (mesh) group.add(mesh);
      }
    }
    if (this.tour !== tour) {
      // Another style took over while this one was building.
      disposeTree(group);
      return null;
    }
    for (const p of this.points.values()) {
      const circle = this.makeFloorCircle(MARKER_RADIUS * 1.3, 0.9);
      circle.position.set(p.floorPos.x, p.floorPos.y + 0.03, p.floorPos.z);
      circle.userData.point = p;
      this.dollhouseMarkers.add(circle);
    }
    for (const mesh of group.children) {
      // Faint floors draw their depth first (see makeDepthPassMaterial). Visible until the first
      // updateDollhouseVisibility(), so compile() below covers its shader too.
      const depthPass = new THREE.Mesh(mesh.geometry, makeDepthPassMaterial(mesh.material));
      depthPass.renderOrder = -3;
      mesh.userData.depthPass = depthPass;
      mesh.add(depthPass);
    }
    // Everything the dollhouse draws goes to the GPU before it is shown, so the fly-in doesn't stall: one texture per
    // frame in the background (waiting for drags/walks to finish first), all at once when the visitor is waiting.
    for (const p of points) {
      for (const texture of [await this.dollhouseTexture(p), p.depth?.texture]) {
        if (!texture || texture.userData.uploaded) continue;
        if (this.dollhouseBackground) await this.yieldSlice();
        if (this.tour !== tour) {
          disposeTree(group);
          return null;
        }
        this.uploadNow(texture);
      }
    }
    if (this.tour !== tour) {
      disposeTree(group);
      return null;
    }
    // Shaders compile in parallel where the browser can (KHR_parallel_shader_compile), with the model hidden. Each
    // build compiles in its own scene: three's compileAsync never settles if a material it waits on is disposed, which
    // happened when a stale build (another style) shared the scene. The timeout is a last resort for the same reason.
    group.visible = true;
    const compileScene = new THREE.Scene();
    compileScene.add(group);
    if (this.renderer.compileAsync) {
      await Promise.race([this.renderer.compileAsync(compileScene, this.camera), new Promise((resolve) => setTimeout(resolve, 5000))]);
    } else {
      this.renderer.compile(compileScene, this.camera);
    }
    compileScene.remove(group);
    if (this.tour !== tour) {
      disposeTree(group);
      return null;
    }
    await this.uploadModel(group);
    if (this.tour !== tour) {
      disposeTree(group);
      return null;
    }
    if (this.dollhouse) {
      // The previous style's model, kept on screen while this one built (see setStyle).
      this.scene.remove(this.dollhouse);
      disposeTree(this.dollhouse);
    }
    this.scene.add(group);
    this.dollhouse = group;
    this.hoveredRoom = null; // the new model's parts start unlit
    this.hoverKey = null;
    group.visible = this.isOverview();
    if (this.isOverview()) this.updateDollhouseVisibility();
    this.markDirty();
    return group;
  }

  /**
   * Draws each part of a new model once into a 1x1 target, a slice at a time, so its buffers are on the GPU before it
   * is shown. Otherwise the first frame with it uploads them all at once: 70 to 145 ms on Landon's wild-north.
   */
  async uploadModel(group) {
    const scene = new THREE.Scene();
    scene.add(group);
    this.uploadTarget ??= new THREE.WebGLRenderTarget(1, 1);
    const parts = group.children;
    const before = parts.map((part) => [part.visible, part.frustumCulled]);
    for (const part of parts) {
      part.visible = false;
      part.frustumCulled = false;
    }
    const previous = this.renderer.getRenderTarget();
    this.sliceStart = performance.now();
    for (const part of parts) {
      if (this.dollhouseBackground && (this.transition || this.fly || this.dragging)) await this.yieldSlice();
      part.visible = true;
      this.renderer.setRenderTarget(this.uploadTarget);
      this.renderer.render(scene, this.camera);
      this.renderer.setRenderTarget(previous);
      part.visible = false;
      await this.maybeYield();
    }
    parts.forEach((part, i) => { [part.visible, part.frustumCulled] = before[i]; });
    scene.remove(group);
  }

  /**
   * Dollhouse from the real scene mesh: triangles are grouped by their nearest capture point, and each group
   * is textured by that point and its neighbors, per pixel picking the closest pano that actually sees it.
   * Ceilings and anything above the cut height are removed so you can look in from above.
   */
  async buildMeshDollhouse(points, onProgress) {
    const sceneMesh = this.cursorTargets[0];
    this.coverMasks = await this.buildCoverMasks(points);
    // The flat ground under each floor is for levels whose floor isn't a static mesh (landscape). Where the mesh has a
    // floor under the points, the ground would only add a grey slab around the house.
    const meshFloors = this.floorsWithMeshFloor(points);
    const grounds = this.groundGeometries(null).filter((g) => !meshFloors.has(g.floor)).map((g) => g.geometry);
    const group = new THREE.Group();
    group.userData.coverMasks = this.coverMasks;
    group.userData.coverTextures = new Map();
    for (const [floor, mask] of this.coverMasks) {
      if (!mask) continue;
      const pixels = new Uint8Array(mask.nx * mask.nz);
      for (let j = 0; j < mask.nz; j++) {
        for (let i = 0; i < mask.nx; i++) {
          const position = { x: mask.minX + (i + 0.5) * DOLLHOUSE_COVER_CELL, z: mask.minZ + (j + 0.5) * DOLLHOUSE_COVER_CELL };
          pixels[j * mask.nx + i] = this.isCovered(mask, position) ? 255 : 0;
        }
      }
      const texture = new THREE.DataTexture(pixels, mask.nx, mask.nz, THREE.RedFormat);
      texture.needsUpdate = true;
      group.userData.coverTextures.set(floor, texture);
    }
    await this.addDollhouseSource(group, sceneMesh.geometry, points, onProgress, sceneMesh);
    for (const geometry of grounds) await this.addDollhouseSource(group, geometry, points);
    return group;
  }

  /** Raycasts the scene mesh; returns the distance to the first hit, or Infinity. */
  castScene(origin, direction, far) {
    const caster = new THREE.Raycaster(origin, direction, 0, far);
    caster.firstHitOnly = true;
    const hits = [];
    this.cursorTargets[0].raycast(caster, hits);
    return hits.length ? Math.min(...hits.map((h) => h.distance)) : Infinity;
  }

  /** Floors where the scene mesh has a floor under most capture points. */
  floorsWithMeshFloor(points) {
    const result = new Set();
    const down = new THREE.Vector3(0, -1, 0);
    for (const floor of new Set(points.map((p) => p.floor))) {
      const own = points.filter((p) => p.floor === floor);
      const hits = own.filter((p) => this.castScene(p.pos, down, p.pos.y - p.floorPos.y + 0.5) < Infinity).length;
      if (hits >= own.length / 2) result.add(floor);
    }
    return result;
  }

  /**
   * Per floor, a grid over the points' area marking which cells have something overhead. A floor whose own points
   * mostly have nothing above them (no ceilings or roof in the export) gets no mask, so nothing is cut there.
   */
  async buildCoverMasks(points) {
    const masks = new Map();
    const up = new THREE.Vector3(0, 1, 0);
    for (const floor of new Set(points.map((p) => p.floor))) {
      const own = points.filter((p) => p.floor === floor);
      const y = own.map((p) => p.floorPos.y).sort((a, b) => a - b)[Math.floor(own.length / 2)] + 0.5;
      const box = new THREE.Box3();
      for (const p of own) box.expandByPoint(p.floorPos);
      const minX = box.min.x - DOLLHOUSE_REACH, minZ = box.min.z - DOLLHOUSE_REACH;
      const nx = Math.ceil((box.max.x - box.min.x + 2 * DOLLHOUSE_REACH) / DOLLHOUSE_COVER_CELL);
      const nz = Math.ceil((box.max.z - box.min.z + 2 * DOLLHOUSE_REACH) / DOLLHOUSE_COVER_CELL);
      const covered = new Uint8Array(nx * nz);
      const origin = new THREE.Vector3();
      for (let j = 0; j < nz; j++) {
        await this.maybeYield();
        for (let i = 0; i < nx; i++) {
          origin.set(minX + (i + 0.5) * DOLLHOUSE_COVER_CELL, y, minZ + (j + 0.5) * DOLLHOUSE_COVER_CELL);
          // Only cells within reach of a point are tested; the rest stay uncovered.
          if (!own.some((p) => Math.hypot(p.pos.x - origin.x, p.pos.z - origin.z) <= DOLLHOUSE_REACH)) continue;
          covered[j * nx + i] = this.castScene(origin, up, DOLLHOUSE_COVER_HEIGHT) < Infinity ? 1 : 0;
        }
      }
      const mask = { minX, minZ, nx, nz, covered, y };
      const underPoints = own.filter((p) => this.isCovered(mask, p.pos)).length;
      masks.set(floor, underPoints >= own.length / 2 ? mask : null);
    }
    return masks;
  }

  isCovered(mask, position) {
    const i = Math.floor((position.x - mask.minX) / DOLLHOUSE_COVER_CELL);
    const j = Math.floor((position.z - mask.minZ) / DOLLHOUSE_COVER_CELL);
    if (i < 0 || j < 0 || i >= mask.nx || j >= mask.nz) return false;
    // A wall's centroid can sit on the border of its room's cells: a covered neighbour counts too.
    for (let dj = -1; dj <= 1; dj++) {
      for (let di = -1; di <= 1; di++) {
        const x = i + di, z = j + dj;
        if (x >= 0 && z >= 0 && x < mask.nx && z < mask.nz && mask.covered[z * mask.nx + x]) return true;
      }
    }
    return false;
  }

  /**
   * Cuts one source mesh into dollhouse parts (see groupDollhouseTriangles). rayMesh: the source as a mesh that
   * already has a bounds tree (the scene mesh). Its parts then get no tree of their own, which took seconds and
   * hundreds of MB on a 13M-triangle scene: dollhouseHits() raycasts rayMesh and looks up the part per triangle.
   */
  async addDollhouseSource(group, geometry, points, onProgress, rayMesh = null) {
    const position = geometry.getAttribute('position');
    const { groups, faceGroup } = await this.groupTriangles({
      positions: position.array,
      index: geometry.index.array,
      points: points.map((p) => ({ x: p.pos.x, z: p.pos.z, floorY: p.floorPos.y, floor: p.floor })),
      masks: group.userData.coverMasks,
      slots: SLOTS, cut: DOLLHOUSE_CUT, reach: DOLLHOUSE_REACH, coverCell: DOLLHOUSE_COVER_CELL,
    }, onProgress);

    const parts = [];
    for (const { owner: ownerIndex, slots, indices, min, max } of groups) {
      const owner = points[ownerIndex];
      const material = makeProjectiveMaterial();
      material.uniforms.uUseAngle.value = 0;
      material.uniforms.uDistanceWeight.value = 1;
      material.uniforms.uUseFallbackColor.value = 1;
      material.uniforms.uClipY.value = owner.floorPos.y + DOLLHOUSE_CUT;
      const mask = group.userData.coverMasks.get(owner.floor);
      const cover = group.userData.coverTextures.get(owner.floor);
      if (cover) {
        material.uniforms.uCover.value = cover;
        material.uniforms.uCoverBounds.value.set(mask.minX, mask.minZ, mask.nx * DOLLHOUSE_COVER_CELL, mask.nz * DOLLHOUSE_COVER_CELL);
        material.uniforms.uHasCover.value = 1;
      }
      for (let i = 0; i < SLOTS; i++) {
        const p = points[slots[i]];
        // The downloads run alongside grouping. Binding the photo first would leave late depth maps disabled.
        const [texture] = p ? await Promise.all([this.dollhouseTexture(p), this.loadDepth(p)]) : [null];
        setSlot(material, i, p, texture, 1);
      }
      const part = new THREE.BufferGeometry();
      part.setAttribute('position', position);
      part.setIndex(new THREE.BufferAttribute(indices, 1));
      // From the grouping: computeBoundingSphere() would read the whole shared position buffer for every part.
      part.boundingBox = new THREE.Box3(new THREE.Vector3(...min), new THREE.Vector3(...max));
      part.boundingSphere = part.boundingBox.getBoundingSphere(new THREE.Sphere());
      const mesh = new THREE.Mesh(part, material);
      mesh.userData.floor = owner.floor;
      mesh.userData.room = owner.room ? `${owner.floor}|${owner.room}` : null;
      mesh.userData.clipY = owner.floorPos.y + DOLLHOUSE_CUT;
      mesh.userData.coverMask = mask;
      if (rayMesh) {
        mesh.raycast = () => {}; // found through rayMesh instead
      } else {
        // Hovering the dollhouse raycasts it every time the pointer moves: a bounds tree per part keeps that cheap.
        part.computeBoundsTree();
      }
      await this.maybeYield();
      group.add(mesh);
      parts.push(mesh);
    }
    if (rayMesh) (group.userData.rayTargets ??= []).push({ mesh: rayMesh, faceGroup, parts });
  }

  /** Runs groupDollhouseTriangles in a worker, or in slices on this thread where workers can't. */
  async groupTriangles(input, onProgress) {
    try {
      dollhouseWorkerUrl ??= URL.createObjectURL(new Blob([`${groupDollhouseTriangles.toString()}
        const arrays = {};
        self.onmessage = ({ data }) => {
          if (data.slice) return arrays[data.name].set(data.slice, data.offset);
          if (data.type) return void (arrays[data.name] = new self[data.type](data.length));
          try {
            const run = groupDollhouseTriangles({ ...data.input, ...arrays });
            let step, reported = 0;
            while (!(step = run.next()).done) {
              if (step.value - reported >= 0.02) self.postMessage({ progress: (reported = step.value) });
            }
            const result = step.value;
            self.postMessage({ result }, [result.faceGroup.buffer, ...result.groups.map((g) => g.indices.buffer)]);
          } catch (error) {
            self.postMessage({ error: String(error) });
          }
        };`], { type: 'text/javascript' }));
      const worker = new Worker(dollhouseWorkerUrl);
      const result = new Promise((resolve, reject) => {
        worker.onmessage = ({ data }) => {
          if (data.progress !== undefined) return onProgress?.(data.progress);
          worker.terminate();
          if (data.error) reject(new Error(data.error));
          else resolve(data.result);
        };
        worker.onerror = (event) => {
          worker.terminate();
          reject(new Error(event.message || 'worker failed'));
        };
      });
      result.catch(() => {}); // awaited below, once everything is sent
      // The arrays are copied, not transferred: walks keep raycasting the scene mesh meanwhile. They go in slices, each
      // in its own task: one message with all of a 13M-triangle mesh blocked the page for about 100 ms.
      const { positions, index, ...rest } = input;
      const SLICE = this.mobile ? (1 << 19) : (1 << 22);
      for (const [name, array] of Object.entries({ positions, index })) {
        worker.postMessage({ name, type: array.constructor.name, length: array.length });
        for (let offset = 0; offset < array.length; offset += SLICE) {
          const slice = array.slice(offset, offset + SLICE);
          worker.postMessage({ name, offset, slice }, [slice.buffer]);
          await this.maybeYield();
        }
      }
      worker.postMessage({ input: rest });
      return await result;
    } catch (error) {
      console.warn('Dollhouse worker unavailable; building on the main thread.', error);
    }
    const run = groupDollhouseTriangles(input);
    let step;
    while (!(step = run.next()).done) {
      onProgress?.(step.value);
      await this.maybeYield();
    }
    return step.value;
  }

  /**
   * Visible dollhouse surfaces under the pointer, nearest first. The scene mesh's parts are found through the scene
   * mesh's own bounds tree (see addDollhouseSource), and only below the cut, which the shader clips per pixel.
   */
  dollhouseHits() {
    this.raycaster.setFromCamera(this.pointer, this.camera);
    this.raycaster.firstHitOnly = false;
    const withinBoundary = (part, point) => point.y <= part.userData.clipY
      && (!part.userData.coverMask || this.isCovered(part.userData.coverMask, point));
    const hits = this.raycaster.intersectObjects(this.dollhouse.children.filter((m) => m.visible), false)
      .filter((hit) => withinBoundary(hit.object, hit.point));
    for (const { mesh, faceGroup, parts } of this.dollhouse.userData.rayTargets || []) {
      for (const hit of this.raycaster.intersectObject(mesh, false)) {
        const part = parts[faceGroup[hit.faceIndex]];
        if (part?.visible && withinBoundary(part, hit.point)) {
          hits.push({ ...hit, object: part });
        }
      }
    }
    return hits.sort((a, b) => a.distance - b.distance);
  }

  /**
   * Turns one pano's depth into a textured mesh. Each surface is kept only by the nearest capture point
   * that can see it, so overlapping scans don't double up, and everything above the cut height is removed.
   */
  buildPanoMesh(point, allPoints, texture) {
    const { w, h, data } = point.depth;
    const nx = Math.min(DOLLHOUSE_GRID, w);
    const ny = Math.round(nx / 2);
    const verts = (nx + 1) * (ny + 1);
    const positions = new Float32Array(verts * 3);
    const uvs = new Float32Array(verts * 2);
    const distances = new Float32Array(verts);
    const c = Math.cos(point.headingRad), s = Math.sin(point.headingRad);

    for (let j = 0; j <= ny; j++) {
      const v = j / ny;
      const lat = (0.5 - v) * Math.PI;
      const py = Math.min(Math.floor(v * h), h - 1);
      for (let i = 0; i <= nx; i++) {
        const u = i / nx;
        const lon = (u - 0.5) * 2 * Math.PI;
        const lx = Math.cos(lat) * Math.cos(lon), ly = Math.cos(lat) * Math.sin(lon), lz = Math.sin(lat);
        const wx = c * lx - s * ly, wy = s * lx + c * ly;          // pano frame -> Unreal world
        const px = Math.floor(u * w) % w;
        const d = data[py * w + px];
        const k = j * (nx + 1) + i;
        distances[k] = d > 0 && d < DOLLHOUSE_RANGE ? d : 0;
        positions[k * 3] = point.pos.x + wy * d;                  // Unreal -> three
        positions[k * 3 + 1] = point.pos.y + lz * d;
        positions[k * 3 + 2] = point.pos.z - wx * d;
        uvs[k * 2] = u;
        uvs[k * 2 + 1] = v;
      }
    }

    const others = allPoints.filter((q) => q !== point && q.depth && q.floor === point.floor && q.pos.distanceTo(point.pos) < DOLLHOUSE_RANGE * 2);
    const cutY = point.floorPos.y + DOLLHOUSE_CUT;
    const indices = [];
    const a = new THREE.Vector3(), b = new THREE.Vector3(), cc = new THREE.Vector3(), centroid = new THREE.Vector3();
    const e1 = new THREE.Vector3(), e2 = new THREE.Vector3(), normal = new THREE.Vector3(), view = new THREE.Vector3();

    const keep = (i0, i1, i2) => {
      const d0 = distances[i0], d1 = distances[i1], d2 = distances[i2];
      if (!d0 || !d1 || !d2) return;
      a.fromArray(positions, i0 * 3); b.fromArray(positions, i1 * 3); cc.fromArray(positions, i2 * 3);
      centroid.copy(a).add(b).add(cc).divideScalar(3);
      if (centroid.y > cutY) return;
      normal.crossVectors(e1.subVectors(b, a), e2.subVectors(cc, a)).normalize();
      // Triangles the camera ray skims along are the "skin" stretched across a depth edge, not real surfaces.
      // Real surfaces seen at a shallow angle (distant floor) still face the camera enough to pass.
      view.subVectors(centroid, point.pos).normalize();
      const facing = Math.abs(normal.dot(view));
      const lo = Math.min(d0, d1, d2), hi = Math.max(d0, d1, d2);
      const jump = hi / lo > 1.3 && hi - lo > 0.15; // distant floor rows differ by less than this
      if (facing < 0.07 || (jump && facing < 0.3)) return;
      if (Math.abs(normal.y) > 0.7 && centroid.y > point.floorPos.y + 1.2) return; // ceilings, table tops seen from below
      const own = centroid.distanceTo(point.pos);
      for (const q of others) {
        if (centroid.distanceTo(q.pos) < own - 0.05 && sees(q, centroid)) return;
      }
      indices.push(i0, i1, i2);
    };

    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const k = j * (nx + 1) + i;
        keep(k, k + nx + 1, k + 1);
        keep(k + 1, k + nx + 1, k + nx + 2);
      }
    }
    if (!indices.length) return null;

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    geometry.setIndex(indices);
    geometry.computeBoundingSphere();
    const mesh = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ map: texture, side: THREE.DoubleSide }));
    mesh.userData.floor = point.floor;
    mesh.userData.clipY = cutY;
    return mesh;
  }

  updateDollhouseVisibility() {
    if (!this.dollhouse) return;
    // Dollhouse: every floor, the selected one solid and the others faint, so you see how they stack. Plan: just
    // the selected floor (from straight above, the floors over it would hide it).
    const plan = this.mode === 'plan';
    this.hoveredFloor = null;
    for (const mesh of this.dollhouse.children) {
      const selected = mesh.userData.floor === this.dollhouseFloor;
      mesh.visible = selected || !plan;
      this.setGhost(mesh, !selected);
      if (!selected) this.setMeshOpacity(mesh, DOLLHOUSE_GHOST_OPACITY);
    }
    for (const circle of this.dollhouseMarkers.children) circle.visible = circle.userData.point.floor === this.dollhouseFloor;
    this.markDirty();
  }

  /**
   * A faint floor is drawn after the solid one, at DOLLHOUSE_GHOST_OPACITY: its depth pass first, then its colour,
   * both before the full-screen pano (renderOrder -1), so a flight into a point still dissolves the photo over it.
   */
  setGhost(mesh, ghost) {
    if (mesh.userData.ghost === ghost) return;
    mesh.userData.ghost = ghost;
    const material = mesh.material;
    material.transparent = ghost;
    material.forceSinglePass = ghost;
    material.depthWrite = !ghost;
    material.depthFunc = ghost ? THREE.EqualDepth : THREE.LessEqualDepth;
    // The depth pass selects the nearest ghost surface; the stencil prevents coplanar parts from blending twice.
    material.stencilWrite = ghost;
    material.stencilRef = 1;
    material.stencilFunc = THREE.NotEqualStencilFunc;
    material.stencilZPass = THREE.ReplaceStencilOp;
    this.setMeshOpacity(mesh, ghost ? DOLLHOUSE_GHOST_OPACITY : 1);
    // All toggled fields above are dynamic WebGL state (no shader defines changed), so skipping needsUpdate avoids a
    // ~200 ms synchronous material re-validation stall when entering the dollhouse or switching floors.
    mesh.renderOrder = ghost ? -2 : 0;
    mesh.userData.depthPass.visible = ghost;
  }

  setMeshOpacity(mesh, opacity) {
    if (mesh.material.uniforms) mesh.material.uniforms.uOpacity.value = opacity;
    else mesh.material.opacity = opacity;
  }

  /** A faint floor under the pointer turns more solid: clicking it selects that floor. */
  setHoveredFloor(floor) {
    if (floor === this.hoveredFloor) return;
    this.hoveredFloor = floor;
    for (const mesh of this.dollhouse?.children || []) {
      if (!mesh.userData.ghost) continue;
      this.setMeshOpacity(mesh, mesh.userData.floor === floor ? DOLLHOUSE_GHOST_HOVER_OPACITY : DOLLHOUSE_GHOST_OPACITY);
    }
    this.markDirty();
  }

  /** The floor a click would select: a faint floor under the pointer with no part of the selected floor in front. */
  floorUnderPointer(hits) {
    if (!this.dollhouse || this.mode !== 'dollhouse') return null;
    if (!hits.length || hits.some((h) => h.object.userData.floor === this.dollhouseFloor)) return null;
    return hits[0].object.userData.floor;
  }

  /**
   * Like Matterport's plan, the room under the pointer lights up, and so does its label. A room is the parts of the
   * model whose nearest capture point has that Room Name, so it follows the walls without any room outlines.
   */
  setHoveredRoom(room) {
    if (room === this.hoveredRoom) return;
    this.hoveredRoom = room;
    for (const mesh of this.dollhouse?.children || []) {
      const uniforms = mesh.material.uniforms;
      if (uniforms) uniforms.uHighlight.value = room && mesh.userData.room === room ? 1 : 0;
    }
    for (const label of this.roomLabels || []) label.el.classList.toggle('hot', label.key === room);
    this.markDirty();
  }

  /** The dollhouse and the 3D floor plan are both views of the model from outside. */
  isOverview(mode = this.mode) {
    return mode === 'dollhouse' || (mode === 'plan' && this.plan3d);
  }

  /** Horizontal direction the view faces, whatever the mode (straight-down views use their screen's up). */
  viewForward() {
    if (this.mode === 'pano' && !this.fly) return new THREE.Vector3(-Math.sin(this.yaw), 0, -Math.cos(this.yaw));
    const forward = this.camera.getWorldDirection(new THREE.Vector3());
    forward.y = 0;
    if (forward.lengthSq() < 0.0025) {
      forward.set(0, 1, 0).applyQuaternion(this.camera.quaternion);
      forward.y = 0;
    }
    if (!isFiniteVector(forward) || forward.lengthSq() < 1e-8) forward.set(-Math.sin(this.yaw) || 0, 0, -Math.cos(this.yaw) || -1);
    return forward.normalize();
  }

  /**
   * Where the camera goes for the dollhouse (45 degrees from above, behind the view direction) or the plan (straight
   * down, the view direction pointing up the screen, through a narrow lens so walls read as lines). Both frame the
   * floor's footprint plus a margin for the walls around the outer points.
   */
  overviewPose(mode, forward) {
    const pts = [...this.points.values()].filter((p) => p.floor === this.dollhouseFloor);
    const box = new THREE.Box3();
    for (const p of pts) box.expandByPoint(p.floorPos);
    const center = box.getCenter(new THREE.Vector3());
    const radius = Math.max(4, box.getSize(new THREE.Vector3()).length() / 2 + 2);
    const back = forward.clone().negate();
    const fov = mode === 'plan' ? PLAN_FOV : this.baseFov();
    const halfFov = Math.min(THREE.MathUtils.degToRad(fov), this.horizontalFov(fov)) / 2;
    if (mode === 'plan') {
      const distance = radius / Math.tan(halfFov) * 1.05;
      // A hair off vertical, so "up" on screen is the way you were facing (and lookAt has a direction to work with).
      const position = center.clone().add(new THREE.Vector3(0, distance, 0)).addScaledVector(back, distance * 0.002);
      return { mode, target: center, position, fov };
    }
    const distance = radius / Math.sin(halfFov) * 1.05;
    const direction = back.multiplyScalar(Math.SQRT1_2).add(new THREE.Vector3(0, Math.SQRT1_2, 0));
    return { mode, target: center, position: center.clone().addScaledVector(direction, distance), fov };
  }

  /** From 360 out to the dollhouse or the plan: the photo dissolves into the model during the first half. */
  async enterOverview(mode) {
    if (this.transition || this.fly) return;
    const token = this.beginNavigation();
    // A model is there to show (the previous style's while a switch builds the new one), or one is built now.
    const dollhouse = this.dollhouse || await this.ensureDollhouse();
    // A walk may have started while it was building (the first build takes a while); that walk wins.
    if (!dollhouse || token !== this.navToken || this.transition || this.fly || this.isOverview()) return;
    const forward = this.viewForward();
    this.closeTag();
    this.mode = mode;
    this.updateModeUi();
    this.updateDollhouseVisibility();
    const pose = this.overviewPose(mode, forward);
    this.startFly(this.camera.position.clone(), pose.position, this.camera.getWorldDirection(new THREE.Vector3()).add(this.camera.position),
      pose.target, () => this.settleOverview(pose), { duration: DOLLHOUSE_FLY_MS, panoFade: 'out', panoPoint: this.current, toFov: pose.fov });
  }

  /** Dollhouse <-> plan: the camera tilts between the two views around the model. */
  switchOverview(mode) {
    const forward = this.viewForward();
    const fromLook = this.controls.target.clone();
    this.mode = mode;
    this.updateModeUi();
    this.updateDollhouseVisibility();
    const pose = this.overviewPose(mode, forward);
    this.startFly(this.camera.position.clone(), pose.position, fromLook, pose.target, () => this.settleOverview(pose),
      { duration: FLY_MS, toFov: pose.fov });
  }

  /** Hands the camera to the orbit controls: the plan only turns and pans (it stays top-down), the dollhouse orbits. */
  settleOverview(pose) {
    const c = this.controls;
    const plan = pose.mode === 'plan';
    c.target.copy(pose.target);
    c.minPolarAngle = 0;
    c.maxPolarAngle = plan ? 0 : Math.PI * 0.49;
    c.mouseButtons = plan
      ? { LEFT: THREE.MOUSE.PAN, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.ROTATE }
      : { LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN };
    c.touches = plan ? { ONE: THREE.TOUCH.PAN, TWO: THREE.TOUCH.DOLLY_ROTATE } : { ONE: THREE.TOUCH.ROTATE, TWO: THREE.TOUCH.DOLLY_PAN };
    c.enabled = true;
    c.update();
  }

  async flyToPano(point) {
    if (this.fly || this.transition || !point) return;
    const token = this.beginNavigation();
    this.pendingWalk = [point];
    this.controls.enabled = false;
    await this.whileLoading('Loading', Promise.all([
      this.bestTexture(point) ? null : this.requestTier(point, point.preview ? 'preview' : 'image'),
      this.loadDepth(point),
    ]));
    if (token !== this.navToken || this.fly || !this.isOverview()) {
      if (this.isOverview() && !this.fly) this.controls.enabled = true;
      return;
    }
    this.pendingWalk = [];
    this.requestTier(point, 'image');
    // Keep facing the way the dollhouse camera looked, levelled.
    const forward = this.camera.getWorldDirection(new THREE.Vector3());
    forward.y = 0;
    if (!isFiniteVector(forward) || forward.lengthSq() < 1e-6) forward.set(-Math.sin(this.yaw) || 0, 0, -Math.cos(this.yaw) || -1);
    forward.normalize();
    const arrive = () => {
      // Snap exactly onto the point in a clean pano state, whatever the fly left behind.
      this.fly = null;
      this.yaw = Math.atan2(-forward.x, -forward.z);
      this.pitch = 0;
      this.zoom = 1;
      this.mode = 'pano';
      this.updateFov();
      this.current = null;
      this.setCurrent(point);
      this.updateModeUi();
    };
    const fromPos = this.camera.position.clone();
    const fromTarget = this.controls.target.clone();
    if (!isFiniteVector(fromPos) || !isFiniteVector(fromTarget)) {
      arrive(); // nothing sensible to fly from
      return;
    }
    // The destination's photo fades in over the model during the second half, so arriving is seamless.
    this.setPanoA(point);
    this.startFly(fromPos, point.pos.clone(), fromTarget, point.pos.clone().add(forward), arrive,
      { duration: DOLLHOUSE_FLY_MS, panoFade: 'in', panoPoint: point, toFov: this.baseFov() });
  }

  /** Back to 360 from the dollhouse: the point we left from, or on another floor the one nearest the model's centre. */
  exitDollhouse() {
    const target = this.current?.floor === this.dollhouseFloor
      ? this.current
      : this.nearestPoint(this.controls.target, this.dollhouseFloor) || this.current;
    return this.flyToPano(target);
  }

  /**
   * panoFade: 'out' (leaving a point) or 'in' (arriving at one) dissolves the full-screen pano of panoPoint over the
   * model. The pano is depth-traced from the moving camera, so it stays in place while it fades.
   */
  startFly(fromPos, toPos, fromLook, toLook, onDone, { duration = FLY_MS, panoFade = null, panoPoint = null, toFov = null } = {}) {
    this.controls.enabled = false;
    this.fly = { fromPos, toPos, fromLook, toLook, onDone, duration: duration * MOTION, panoFade, panoPoint, progress: 0, start: performance.now(),
      fromFov: this.camera.fov, toFov: toFov ?? this.camera.fov };
  }

  /** Opacity of the full-screen pano during a fly: fully there at the point, gone half way out. */
  flyPanoOpacity() {
    const fly = this.fly;
    if (!fly?.panoFade) return 0;
    const t = fly.progress;
    return fly.panoFade === 'out' ? 1 - THREE.MathUtils.smoothstep(t, 0, 0.5) : THREE.MathUtils.smoothstep(t, 0.5, 1);
  }

  // --- input ---------------------------------------------------------------------------------

  bindInput() {
    const canvas = this.renderer.domElement;
    let drag = null;
    // Pointers down on the canvas, for two-finger pinch zoom in 360 and multi-touch tap suppression in all modes.
    const pointers = new Map();
    let pinch = null;
    let gestureHadMultiTouch = false;
    const spread = () => {
      const [a, b] = [...pointers.values()];
      return a && b ? Math.hypot(a.x - b.x, a.y - b.y) : 0;
    };
    const tapSlop = (isTouch) => (isTouch ? 12 : 6);

    // Prevent iOS Safari native pinch-zoom from hijacking two-finger gestures on the canvas.
    const preventGesture = (e) => e.preventDefault();
    canvas.addEventListener('gesturestart', preventGesture, { passive: false });
    canvas.addEventListener('gesturechange', preventGesture, { passive: false });

    canvas.addEventListener('pointerdown', (e) => {
      // Taps have no pointermove before them, so aim from here.
      this.updatePointer(e);
      this.closeTag();
      this.inertia = null;
      const isTouch = e.pointerType === 'touch';
      if (isTouch) this.cursor.visible = false;
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, isTouch });
      if (this.mode === 'pano') {
        try { canvas.setPointerCapture(e.pointerId); } catch {}
      }
      if (pointers.size >= 2) {
        // Any multi-finger gesture cancels single-finger drag and can never fire a tap click.
        gestureHadMultiTouch = true;
        drag = null;
        if (this.mode === 'pano' && pointers.size === 2) {
          const s = spread();
          pinch = s > 1 ? { spread: s, zoom: this.zoom } : null;
          this.dragging = true;
          this.hideHint();
          this.markDirty();
        }
        return;
      }
      gestureHadMultiTouch = false;
      drag = {
        id: e.pointerId,
        startX: e.clientX,
        startY: e.clientY,
        x: e.clientX,
        y: e.clientY,
        maxDist: 0,
        isTouch,
        vx: 0,
        vy: 0,
        lastTime: performance.now(),
      };
      if (this.mode === 'pano') $('stage').classList.add('dragging');
    });

    canvas.addEventListener('pointermove', (e) => {
      this.updatePointer(e);
      const tracked = pointers.get(e.pointerId);
      if (tracked) {
        tracked.x = e.clientX;
        tracked.y = e.clientY;
      }
      if (pinch && pointers.size >= 2 && this.mode === 'pano') {
        this.lastInteraction = performance.now();
        const now = spread();
        if (now > 1 && pinch.spread > 1) {
          this.zoom = THREE.MathUtils.clamp(pinch.zoom * pinch.spread / now, ZOOM_MIN, ZOOM_MAX);
          this.updateFov();
          this.markDirty();
        }
        return;
      }
      // Only moving the view counts: hovering alone used to hold back the full-resolution upload indefinitely,
      // so the view stayed on the 4K copy for as long as the mouse kept moving.
      if (!drag || drag.id !== e.pointerId) return;
      const now = performance.now();
      this.lastInteraction = now;
      const dx = e.clientX - drag.x;
      const dy = e.clientY - drag.y;
      const dist = Math.hypot(e.clientX - drag.startX, e.clientY - drag.startY);
      drag.maxDist = Math.max(drag.maxDist, dist);
      drag.x = e.clientX;
      drag.y = e.clientY;
      this.dragging = drag.maxDist > tapSlop(drag.isTouch);
      if (this.dragging) this.hideHint();
      if (this.mode !== 'pano') return; // OrbitControls handles the dollhouse
      // Grab-to-pan: the view follows the pointer at a rate that matches the current zoom.
      const radiansPerPixel = THREE.MathUtils.degToRad(this.camera.fov) / Math.max(1, canvas.clientHeight);
      const dYaw = dx * radiansPerPixel;
      const dPitch = dy * radiansPerPixel;
      this.yaw += dYaw;
      this.pitch = THREE.MathUtils.clamp(this.pitch + dPitch, -1.45, 1.45);
      if (drag.isTouch) {
        const dtSec = Math.max((now - drag.lastTime) / 1000, 0.008);
        const blend = 0.45;
        drag.vx = drag.vx * (1 - blend) + THREE.MathUtils.clamp(dYaw / dtSec, -8, 8) * blend;
        drag.vy = drag.vy * (1 - blend) + THREE.MathUtils.clamp(dPitch / dtSec, -6, 6) * blend;
      }
      drag.lastTime = now;
      this.markDirty();
    });

    const release = (e) => {
      pointers.delete(e.pointerId);
      if (pointers.size < 2) pinch = null;
    };
    const end = (e) => {
      const finishingDrag = drag && drag.id === e.pointerId ? drag : null;
      const wasTap = !!finishingDrag && !gestureHadMultiTouch && finishingDrag.maxDist <= tapSlop(finishingDrag.isTouch);
      const now = performance.now();
      if (finishingDrag && finishingDrag.isTouch && !wasTap && this.mode === 'pano' && !REDUCED_MOTION
        && (now - finishingDrag.lastTime) < 80 && Math.hypot(finishingDrag.vx, finishingDrag.vy) > 0.15) {
        this.inertia = { vx: finishingDrag.vx, vy: finishingDrag.vy };
      }
      release(e);
      if (pointers.size === 1 && this.mode === 'pano') {
        // Lifting one finger after a pinch smoothly resumes single-finger panning (without allowing a tap click).
        const [[remainId, remain]] = pointers.entries();
        drag = {
          id: remainId,
          startX: remain.x,
          startY: remain.y,
          x: remain.x,
          y: remain.y,
          maxDist: Infinity,
          isTouch: remain.isTouch,
          vx: 0,
          vy: 0,
          lastTime: now,
        };
        this.dragging = true;
        return;
      }
      if (pointers.size === 0) {
        $('stage').classList.remove('dragging');
        drag = null;
        this.dragging = false;
        gestureHadMultiTouch = false;
        if (wasTap) {
          this.updatePointer(e);
          this.click();
        }
      } else if (finishingDrag) {
        drag = null;
      }
    };
    canvas.addEventListener('pointerup', end);
    // A drag the browser takes over or loses (touch gesture, focus change) must end too: a stuck `dragging` hid the
    // cursor and held back every texture upload, leaving the view on its low-resolution copy.
    const cancel = (e) => {
      if (e?.pointerId != null) release(e);
      else {
        pointers.clear();
        pinch = null;
      }
      if (pointers.size === 0) {
        drag = null;
        this.dragging = false;
        gestureHadMultiTouch = false;
        this.inertia = null;
        $('stage').classList.remove('dragging');
      } else if (drag && e?.pointerId === drag.id) {
        drag = null;
      }
    };
    canvas.addEventListener('pointercancel', cancel);
    canvas.addEventListener('lostpointercapture', (e) => { if (pointers.has(e.pointerId)) cancel(e); });
    window.addEventListener('blur', () => cancel());

    canvas.addEventListener('wheel', (e) => {
      this.lastInteraction = performance.now();
      this.inertia = null;
      this.stopGuided();
      if (this.mode !== 'pano') return;
      e.preventDefault();
      this.zoom = THREE.MathUtils.clamp(this.zoom * Math.exp(e.deltaY * 0.001), ZOOM_MIN, ZOOM_MAX);
      this.updateFov();
      this.markDirty();
    }, { passive: false });

    // The guided tour hands control back at the first press anywhere except its own button.
    document.addEventListener('pointerdown', (e) => {
      if (this.guided && !$('btn-tour').contains(e.target)) this.stopGuided();
    }, true);

    window.addEventListener('keydown', (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      this.lastInteraction = performance.now();
      this.inertia = null;
      if (e.key !== 'p' && e.key !== 'P') this.stopGuided();
      const step = 0.08;
      if (e.key === 'ArrowLeft') { this.yaw += step; this.markDirty(); }
      else if (e.key === 'ArrowRight') { this.yaw -= step; this.markDirty(); }
      else if (e.key === 'ArrowUp') { this.pitch = Math.min(this.pitch + step, 1.45); this.markDirty(); }
      else if (e.key === 'ArrowDown') { this.pitch = Math.max(this.pitch - step, -1.45); this.markDirty(); }
      else if (e.key === 'f' || e.key === 'F') toggleFullscreen();
      else if (e.key === 'm' || e.key === 'M') this.toggleMeasure();
      else if (e.key === 'p' || e.key === 'P') this.toggleGuided();
      else if (e.key === 'Escape') {
        this.closeTag();
        this.hideStylePreview();
        this.toggleMeasure(false);
      }
      else if (e.key === '1') this.setMode('pano');
      else if (e.key === '2') this.setMode('dollhouse');
      else if (e.key === '3') this.setMode('plan');
    });

    $('btn-pano').onclick = () => this.setMode('pano');
    $('btn-dollhouse').onclick = () => this.setMode('dollhouse');
    $('btn-plan').onclick = () => this.setMode('plan');
    $('btn-fullscreen').onclick = toggleFullscreen;
    $('btn-share').onclick = () => this.share();
    $('btn-measure').onclick = () => this.toggleMeasure();
    $('btn-tour').onclick = () => this.toggleGuided();
  }

  updatePointer(e) {
    const rect = this.canvasRect || this.renderer.domElement.getBoundingClientRect();
    if (!(rect.width > 0 && rect.height > 0)) return;
    this.pointer.set(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
    this.isTouchPointer = e.pointerType === 'touch';
    this.pointerActive = !this.isTouchPointer;
    if (!this.isTouchPointer) this.markDirty();
  }

  /**
   * Surface under the pointer in pano mode. The exported mesh gives exact positions and clean face normals;
   * where something that isn't in the mesh (foliage, characters) sits in front, the pano's depth takes over.
   * Normals snap flat on floors and upright on walls, like Matterport's cursor.
   */
  surfaceHit() {
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const ray = this.raycaster.ray;
    const p = this.current;
    const depth = p.depth ? depthAlongSmooth(p, ray.direction) : 0;
    let hit = null;
    let normal = null;

    if (this.cursorTargets) {
      this.raycaster.firstHitOnly = true;
      const hits = [];
      for (const mesh of this.cursorTargets) mesh.raycast(this.raycaster, hits);
      hits.sort((x, y) => x.distance - y.distance);
      const first = hits[0];
      if (first && first.distance < 40) {
        if (depth > 0 && depth < first.distance - Math.max(0.15, first.distance * 0.05)) {
          hit = ray.at(depth, new THREE.Vector3());
        } else {
          hit = first.point.clone();
          normal = first.face.normal.clone();
        }
      }
    }

    if (!hit && depth > 0 && depth < 30) {
      hit = ray.at(depth, new THREE.Vector3());
    }
    if (hit && !normal && p.depth) {
      // Normal from the depth map, over a wide enough baseline (~1.7 degrees) to average out texel steps.
      const dir = ray.direction;
      const side = new THREE.Vector3().crossVectors(dir, new THREE.Vector3(0, 1, 0));
      if (side.lengthSq() < 1e-6) side.set(1, 0, 0);
      side.normalize();
      const up = new THREE.Vector3().crossVectors(side, dir).normalize();
      const eps = 0.03;
      const sample = (offset) => {
        const d2 = dir.clone().add(offset).normalize();
        const t = depthAlongSmooth(p, d2);
        return t ? p.pos.clone().addScaledVector(d2, t) : null;
      };
      const h1 = sample(side.clone().multiplyScalar(eps)), h2 = sample(side.clone().multiplyScalar(-eps));
      const h3 = sample(up.clone().multiplyScalar(eps)), h4 = sample(up.clone().multiplyScalar(-eps));
      if (h1 && h2 && h3 && h4) normal = new THREE.Vector3().crossVectors(h1.sub(h2), h3.sub(h4)).normalize();
    }
    if (!hit) {
      if (ray.direction.y > -0.02) return null;
      const t = (p.floorPos.y - ray.origin.y) / ray.direction.y;
      if (!(t > 0 && t < 25)) return null;
      hit = ray.at(t, new THREE.Vector3());
      normal = new THREE.Vector3(0, 1, 0);
    }
    if (!normal || !Number.isFinite(normal.x)) normal = ray.direction.clone().negate();
    if (normal.dot(ray.direction) > 0) normal.negate();

    if (normal.y > 0.8) normal.set(0, 1, 0);
    else if (Math.abs(normal.y) < 0.25) { normal.y = 0; normal.normalize(); }
    return { hit, normal };
  }

  hoveredMarker(group) {
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hits = this.raycaster.intersectObjects(group.children.filter((c) => c.visible), false);
    return hits.length ? hits[0].object.userData.point : null;
  }

  click() {
    if (this.transition || this.fly) return;
    this.hideHint();
    if (this.measure) return this.measureClick();

    if (this.isOverview()) {
      let target = this.hoveredMarker(this.dollhouseMarkers);
      if (!target && this.dollhouse) {
        // Clicking the selected floor flies to the nearest capture point to where you clicked (straight through
        // a faint floor above it). Clicking only a faint floor selects that floor.
        const hits = this.dollhouseHits();
        const hit = hits.find((h) => h.object.userData.floor === this.dollhouseFloor);
        if (hit) target = this.nearestPoint(hit.point, this.dollhouseFloor);
        else if (hits.length) return this.goToFloor(hits[0].object.userData.floor);
      }
      if (target) this.flyToPano(target);
      return;
    }

    if (this.mode !== 'pano' || !this.current) return;
    const marker = this.hoveredMarker(this.markers);
    if (marker) return this.show(marker);

    // Clicking a surface goes to the closest visible point near where you clicked, like Matterport.
    const surface = this.surfaceHit();
    if (!surface) return;
    const target = this.nearestPoint(surface.hit, this.current.floor, (p) => p !== this.current && (!this.current.depth || sees(this.current, new THREE.Vector3(p.floorPos.x, this.current.floorPos.y + 0.05, p.floorPos.z), 0.3)));
    if (target && target.floorPos.distanceTo(surface.hit) < 6) this.show(target);
  }

  nearestPoint(position, floor, filter = () => true) {
    let best = null;
    let bestDistance = Infinity;
    for (const p of this.points.values()) {
      if (p.floor !== floor || !filter(p)) continue;
      const d = Math.hypot(p.floorPos.x - position.x, p.floorPos.z - position.z);
      if (d < bestDistance) { best = p; bestDistance = d; }
    }
    return best;
  }

  async setMode(mode) {
    if (mode === this.mode || this.transition || this.fly) return;
    this.toggleMeasure(false);
    if (this.isOverview(mode)) {
      return this.isOverview() ? this.switchOverview(mode) : this.enterOverview(mode);
    }
    if (this.isOverview() && mode === 'pano') return this.exitDollhouse();
    // Tours without depth: the 2D plan image.
    this.closeTag();
    this.mode = mode;
    this.updateModeUi();
    if (mode === 'plan') {
      this.planView.resize();
      this.planView.draw();
    }
  }

  updateModeUi() {
    const mode = this.mode;
    $('btn-measure').disabled = mode !== 'pano';
    $('btn-pano').classList.toggle('active', mode === 'pano');
    $('btn-dollhouse').classList.toggle('active', mode === 'dollhouse');
    $('btn-plan').classList.toggle('active', mode === 'plan');
    $('plan-overlay').hidden = mode !== 'plan' || this.plan3d;
    $('minimap').hidden = mode !== 'pano' || !this.hasPlans() || this.plan3d;
    this.markers.visible = mode === 'pano';
    this.cursor.visible = false;
    this.dollhouseMarkers.visible = this.isOverview();
    if (this.dollhouse) this.dollhouse.visible = this.isOverview();
    this.setHoveredRoom(null);
    this.hoverKey = null;
    this.controls.enabled = false;
    this.updateFloorButtons();
    // The minimap can't measure itself while hidden, so size it again once it is back.
    if (!$('minimap').hidden) {
      this.minimap.resize();
      this.minimap.draw();
    }
    this.markDirty();
  }

  hasPlans() { return [...this.floors.values()].some((f) => f.plan); }

  buildFloorButtons() {
    const container = $('floors');
    container.innerHTML = '';
    const floorIndices = [...new Set([...this.points.values()].map((p) => p.floor))].sort((a, b) => a - b);
    if (floorIndices.length < 2) return;
    for (const index of floorIndices) {
      const button = document.createElement('button');
      button.textContent = this.floorName(index);
      button.dataset.floor = index;
      button.onclick = () => this.goToFloor(index);
      container.appendChild(button);
    }
  }

  updateFloorButtons() {
    const active = this.isOverview() ? this.dollhouseFloor : this.current?.floor;
    for (const button of $('floors').children) {
      button.classList.toggle('active', Number(button.dataset.floor) === active);
    }
  }

  setLoading(on, text) {
    $('loading').hidden = !on;
    if (text) $('loading-text').textContent = text;
  }

  /** Shows the loading indicator while a promise runs. Counted, so one load finishing doesn't hide another's. */
  async whileLoading(text, promise) {
    this.loadingCount++;
    this.setLoading(true, text);
    try {
      return await promise;
    } finally {
      if (--this.loadingCount <= 0) {
        this.loadingCount = 0;
        this.setLoading(false);
      }
    }
  }

  /** Vertical FOV from the screen shape and the scroll zoom (see VIEW_HFOV). */
  updateFov() {
    // A fly animates the lens itself (see frame()); the plan keeps its narrow one.
    if (this.fly) return;
    if (this.mode === 'plan' && this.plan3d) this.camera.fov = PLAN_FOV;
    else if (this.mode === 'dollhouse') this.camera.fov = this.baseFov();
    else this.camera.fov = this.baseFov(this.zoom);
    this.camera.updateProjectionMatrix();
  }

  /** Vertical FOV for 360 and the dollhouse at this screen shape, before scroll zoom. */
  baseFov(zoom = 1) {
    const tanHalf = (deg) => Math.tan(THREE.MathUtils.degToRad(deg) / 2);
    const base = Math.min(tanHalf(VIEW_HFOV) / this.camera.aspect, tanHalf(VIEW_MAX_VFOV));
    return THREE.MathUtils.radToDeg(2 * Math.atan(base * zoom));
  }

  /** Horizontal FOV in radians for a vertical FOV in degrees (the camera's by default). */
  horizontalFov(fov = this.camera.fov) {
    return 2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(fov) / 2) * this.camera.aspect);
  }

  resize() {
    const stage = $('stage');
    const w = Math.round(stage?.clientWidth || window.innerWidth);
    const h = Math.round(stage?.clientHeight || window.innerHeight);
    // A hidden or minimized window can report 0 x 0: the aspect would be NaN, and a camera placed from it (the
    // dollhouse view, the fly back to a point) stays NaN for good. Keep the last real size instead.
    if (!(w > 0 && h > 0)) return;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, this.mobile ? 1.5 : 2));
    this.renderer.setSize(w, h);
    this.canvasRect = this.renderer.domElement.getBoundingClientRect();
    this.camera.aspect = w / h;
    this.updateFov();
    $('minimap').hidden = this.mode !== 'pano' || !this.hasPlans() || this.plan3d;
    this.minimap.resize();
    this.planView.resize();
    this.minimap.draw();
    if (this.mode === 'plan') this.planView.draw();
    if (this.openedTag) this.positionCard();
    this.markDirty();
  }

  // --- background preloading ----------------------------------------------------------------
  // After the first panorama, every point's preview and depth map download in the background, nearest first: this
  // style's, then the other styles'. Wherever you stand, the other styles' copy of that spot comes first, so a style
  // switch there is instant. Only compressed bytes are kept (PREFETCH_BUDGET_BYTES in all); decoding and the GPU upload
  // still happen when a point is shown, off the main thread. Nothing downloads while the view moves.

  /** The compressed bytes of a file: from the preload cache when it got there first, else a normal download. */
  fetchBlob(url) {
    this.requestedUrls.add(url);
    const cached = this.prefetched.get(url);
    if (!cached) return fetchBlobNow(url);
    // Drop the cached Blob once handed off so JS heap doesn't duplicate the browser HTTP cache.
    this.prefetched.delete(url);
    return cached.then((blob) => {
      if (blob) this.prefetchBytes = Math.max(0, this.prefetchBytes - blob.size);
      return blob || fetchBlobNow(url);
    });
  }

  /** A style's tour.json, fetched once. */
  styleTour(style) {
    if (!this.styleTours.has(style.id)) {
      const tour = fetch(style.url, { cache: 'no-cache' }).then((response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return response.json();
      });
      tour.catch(() => this.styleTours.delete(style.id));
      this.styleTours.set(style.id, tour);
    }
    return this.styleTours.get(style.id);
  }

  otherStyles() {
    return (this.styles?.list || []).filter((style) => style.id !== this.styles.current);
  }

  afterArrival(point) {
    // On mobile, start the scene mesh after the first panorama is already visible on screen.
    if (this.mobile && this.pendingMeshFile && !this.meshTimer) {
      this.meshTimer = setTimeout(() => {
        this.meshTimer = null;
        this.ensureSceneMesh();
      }, 400);
    }
    // Other styles' copy of this spot first: the walking copy when there is one, so a switch here lands sharp.
    for (const style of this.otherStyles()) {
      this.styleTour(style).then((tour) => {
        const same = tour.points?.find((q) => q.id === point.id);
        if (same) this.enqueuePrefetch(tourFiles({ points: [same] }, new URL('./', style.url), null, this.mobile ? ['preview', 'depth'] : ['medium', 'preview', 'depth']), true);
      }).catch(() => {});
    }
    if (this.prefetchQueue) return;
    // First arrival: the whole tour, nearest first, then a dollhouse in the background (desktop only).
    this.prefetchQueue = [];
    if (this.mobile) {
      // On mobile, only prefetch the nearest few points' previews/depth to avoid burning bandwidth and RAM.
      const near = tourFiles(this.tour, this.baseUrl, point.position, ['preview', 'depth']).slice(0, 8);
      this.enqueuePrefetch(near);
      return;
    }
    this.enqueuePrefetch(tourFiles(this.tour, this.baseUrl, point.position, ['preview', 'depth']));
    for (const style of this.otherStyles()) {
      this.styleTour(style).then((tour) => {
        this.enqueuePrefetch(tourFiles(tour, new URL('./', style.url), point.position, ['preview', 'depth']));
      }).catch(() => {});
    }
    this.backgroundDollhouseLater();
  }

  /** The dollhouse starts building a moment after arriving, when the first panorama has settled. */
  backgroundDollhouseLater() {
    if (!this.hasDepth || this.mobile) return;
    clearTimeout(this.dollhouseTimer);
    this.dollhouseTimer = setTimeout(() => {
      if (!this.dollhousePromise) this.ensureDollhouse(true);
    }, 1500);
  }

  enqueuePrefetch(urls, front = false) {
    if (!this.prefetchQueue) this.prefetchQueue = [];
    const fresh = urls.filter((url) => !this.prefetched.has(url) && !this.requestedUrls.has(url));
    if (front) this.prefetchQueue = [...fresh, ...this.prefetchQueue.filter((url) => !fresh.includes(url))];
    else this.prefetchQueue.push(...fresh.filter((url) => !this.prefetchQueue.includes(url)));
    this.pumpPrefetch();
  }

  pumpPrefetch() {
    const concurrency = this.mobile ? MOBILE_PREFETCH_CONCURRENCY : PREFETCH_CONCURRENCY;
    const budget = this.mobile ? MOBILE_PREFETCH_BUDGET_BYTES : PREFETCH_BUDGET_BYTES;
    while (this.prefetchRunning < concurrency && this.prefetchQueue?.length && this.prefetchBytes < budget) {
      if (this.transition || this.fly || this.dragging) {
        clearTimeout(this.prefetchTimer);
        this.prefetchTimer = setTimeout(() => this.pumpPrefetch(), 250);
        return;
      }
      const url = this.prefetchQueue.shift();
      if (this.prefetched.has(url) || this.requestedUrls.has(url)) continue;
      this.prefetchRunning++;
      const blob = fetch(url, { priority: 'low' })
        .then((response) => (response.ok ? response.blob() : null))
        .then((result) => {
          if (result) this.prefetchBytes += result.size;
          else this.prefetched.delete(url);
          return result;
        })
        .catch(() => { this.prefetched.delete(url); return null; })
        .finally(() => {
          this.prefetchRunning--;
          this.pumpPrefetch();
        });
      this.prefetched.set(url, blob);
    }
  }

  // --- styles --------------------------------------------------------------------------------
  // A tour captured in several styles (Unreal: Styles on the Pano 360 Camera) has the same points under other data
  // layers. A style's swatch swaps the whole tour in place: the photo cross-fades where you stand, and the scene mesh and
  // the dollhouse are rebuilt from the new style.

  // The styles sit side by side, one tap each (ResVR, Oct 12: "three dots or three individual icons instead of a
  // drop-down"): a swatch per style, the current one's name beside them. A swatch takes the style's `color` from
  // tour.json when it has one, else one of a few greys in list order.
  buildStylePicker() {
    const picker = $('style-picker');
    if (!this.styles || this.styles.list.length < 2) return;
    picker.hidden = false;
    document.body.classList.add('has-styles');
    const swatches = $('style-swatches');
    const preview = $('style-preview');
    preview.onclick = () => {
      const id = preview.dataset.style;
      this.hideStylePreview();
      this.setStyle(id);
    };
    let lastTouchDown = 0;
    picker.addEventListener('pointerdown', (e) => {
      if (e.pointerType === 'touch') lastTouchDown = performance.now();
    }, true);
    picker.onpointerenter = () => clearTimeout(this.stylePreviewHideTimer);
    picker.onpointerleave = () => this.scheduleStylePreviewHide();
    preview.onpointerenter = () => clearTimeout(this.stylePreviewHideTimer);
    preview.onpointerleave = () => this.scheduleStylePreviewHide();
    preview.onblur = () => this.scheduleStylePreviewHide();
    swatches.replaceChildren(...this.styles.list.map((style, i) => {
      const item = document.createElement('button');
      item.type = 'button';
      item.setAttribute('role', 'radio');
      item.dataset.style = style.id;
      item.title = style.name;
      item.setAttribute('aria-label', style.name);
      const dot = document.createElement('span');
      dot.className = 'swatch';
      dot.style.background = /^#[0-9a-f]{6}$/i.test(style.color ?? '') ? style.color : STYLE_SWATCHES[i % STYLE_SWATCHES.length];
      item.append(dot);
      item.onclick = () => {
        this.hideStylePreview();
        this.setStyle(style.id);
      };
      // A look before switching (ResVR, Oct 14): this spot in that style, the way you're facing.
      // Skip touch-synthesized enter/focus so tapping a swatch switches on the first tap without flashing a preview.
      item.onpointerenter = (event) => {
        if (event.pointerType === 'touch') return;
        this.showStylePreview(style, item);
      };
      item.onfocus = () => {
        if (performance.now() - lastTouchDown < 500) return;
        this.showStylePreview(style, item);
      };
      item.onblur = (event) => {
        if (!preview.contains(event.relatedTarget)) this.scheduleStylePreviewHide();
      };
      item.onkeydown = (event) => {
        if (event.ctrlKey || event.metaKey || event.altKey) return;
        const keys = ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End'];
        if (!keys.includes(event.key)) return;
        event.preventDefault();
        event.stopPropagation();
        this.lastInteraction = performance.now();
        this.stopGuided();
        const count = this.styles.list.length;
        const index = event.key === 'Home' ? 0 : event.key === 'End' ? count - 1
          : (i + (event.key === 'ArrowLeft' || event.key === 'ArrowUp' ? -1 : 1) + count) % count;
        swatches.children[index].focus();
        swatches.children[index].click();
      };
      return item;
    }));
    this.updateStyleUi();
  }

  /**
   * Under the picker, a small window onto where you stand in another style: the same point's panorama (or the
   * nearest on this floor), its middle turned to the way you're facing. The style's tour.json is fetched once
   * and kept, as switching does.
   */
  async showStylePreview(style, item) {
    const box = $('style-preview');
    clearTimeout(this.stylePreviewHideTimer);
    const token = (this.stylePreviewToken = (this.stylePreviewToken || 0) + 1);
    box.dataset.style = style.id;
    box.setAttribute('aria-label', `Switch to ${style.name}`);
    $('style-preview-name').textContent = style.name;
    $('style-preview-hint').textContent = style.id === this.styles.current ? 'Your current style' : 'Click to switch';
    const pic = box.querySelector('.pic');
    pic.style.backgroundImage = '';
    box.hidden = false;
    const right = window.innerWidth - item.getBoundingClientRect().right;
    box.style.right = `${THREE.MathUtils.clamp(right - 60, 8, Math.max(8, window.innerWidth - box.offsetWidth - 8))}px`;
    let url = null, heading = 0;
    try {
      const here = this.isOverview() ? this.nearestPoint(this.controls.target, this.dollhouseFloor) : this.current;
      const tour = style.id === this.styles.current ? this.tour : await this.styleTour(style);
      if (token !== this.stylePreviewToken || !here) return;
      const points = tour.points || [];
      const near = (p) => Math.hypot((p.position?.x ?? 0) - here.position.x, (p.position?.y ?? 0) - here.position.y);
      const sameFloor = points.filter((p) => (p.floor ?? 0) === (here.floor ?? 0));
      const candidates = sameFloor.length ? sameFloor : points;
      const point = points.find((p) => p.id === here.id)
        || candidates.reduce((best, p) => (!best || near(p) < near(best) ? p : best), null);
      heading = THREE.MathUtils.degToRad(Number(point?.heading) || 0);
      const file = point?.preview || point?.image;
      if (file) url = new URL(file, style.id === this.styles.current ? this.baseUrl : new URL('./', style.url)).href;
    } catch (error) {
      console.warn('No preview for style', style.id, error);
    }
    if (token !== this.stylePreviewToken || !url) return;
    const forward = this.viewForward();
    const yaw = Math.atan2(-forward.x, -forward.z);
    const pitch = this.mode === 'pano' ? this.pitch : Math.asin(this.camera.getWorldDirection(new THREE.Vector3()).y);
    const x = 0.5 - (yaw + heading) / (2 * Math.PI);
    const at = (((3 * (x - Math.floor(x)) - 0.5) / 2) * 100).toFixed(2);
    const imageHeight = pic.clientWidth * 3 / 2, travel = imageHeight - pic.clientHeight;
    const top = THREE.MathUtils.clamp((0.5 - pitch / Math.PI) * imageHeight - pic.clientHeight / 2, 0, Math.max(0, travel));
    pic.style.backgroundImage = `url("${url}")`;
    pic.style.backgroundPosition = `${at}% ${travel > 0 ? top / travel * 100 : 50}%`;
  }

  scheduleStylePreviewHide() {
    clearTimeout(this.stylePreviewHideTimer);
    // Briefly tolerate leaving the picker or card before dismissing the preview.
    this.stylePreviewHideTimer = setTimeout(() => {
      if ($('style-picker').matches(':hover') || $('style-preview').matches(':hover')) return;
      this.hideStylePreview();
    }, STYLE_PREVIEW_HIDE_MS);
  }

  hideStylePreview() {
    clearTimeout(this.stylePreviewHideTimer);
    this.stylePreviewToken = (this.stylePreviewToken || 0) + 1;
    $('style-preview').hidden = true;
    delete $('style-preview').dataset.style;
  }

  updateStyleUi() {
    if (!this.styles) return;
    const current = this.styles.list.find((s) => s.id === this.styles.current);
    $('style-name').textContent = current?.name || '';
    for (const item of $('style-swatches').children) {
      item.setAttribute('aria-checked', String(item.dataset.style === this.styles.current));
      item.tabIndex = item.dataset.style === this.styles.current ? 0 : -1;
    }
  }

  async setStyle(id) {
    const style = this.styles?.list.find((s) => s.id === id);
    if (!style || id === this.styles.current || this.transition || this.fly || !this.current) return;
    const token = this.beginNavigation();
    const here = this.current;
    const overtaken = () => token !== this.navToken || this.transition || this.fly || this.current !== here;

    let next;
    try {
      const tour = await this.whileLoading('Loading style', this.styleTour(style));
      if (!tour.points?.length) throw new Error('no points');
      next = this.readTour(tour, new URL('./', style.url));
    } catch (error) {
      console.warn('Could not load style', style.id, error);
      return;
    }
    // The same spot in the new style: the point with the same id, or the nearest one on this floor.
    const sameFloor = [...next.points.values()].filter((p) => p.floor === here.floor);
    const target = next.points.get(here.id)
      || (sameFloor.length ? sameFloor : [...next.points.values()]).reduce((a, b) => (a.pos.distanceTo(here.pos) <= b.pos.distanceTo(here.pos) ? a : b));
    this.pendingWalk = [target];
    await this.whileLoading('Loading style', Promise.all([
      this.requestTier(target, target.preview ? 'preview' : 'image'),
      this.loadDepth(target),
    ]));
    if (overtaken() || !this.bestTexture(target)) {
      this.retire([...next.points.values()]);
      return;
    }
    this.pendingWalk = [];

    const old = [...this.points.values()];
    const overview = this.isOverview();
    this.applyTour(next);
    const tour = this.tour;
    this.styles.current = id;
    this.updateStyleUi();
    const url = new URL(location.href);
    url.searchParams.set('style', id);
    history.replaceState(null, '', url);
    this.buildFloorButtons();
    // In the dollhouse, the old model draws the old scene mesh's positions until it is replaced: freeing that mesh now
    // would only upload them again.
    const oldMesh = this.dropSceneMesh(!overview);
    if (next.tour.mesh?.file) {
      if (this.mobile && !overview) {
        this.pendingMeshFile = next.tour.mesh.file;
        this.meshReady = Promise.resolve(null);
      } else {
        this.meshReady = this.loadSceneMesh(next.tour.mesh.file);
      }
    } else {
      this.meshReady = Promise.resolve(null);
    }
    // The new style's files move to the front of the preload queue (capped on mobile).
    const stylePrefetch = tourFiles(next.tour, next.baseUrl, here.position, ['preview', 'depth']);
    this.enqueuePrefetch(this.mobile ? stylePrefetch.slice(0, 8) : stylePrefetch, true);

    if (overview) {
      // The old model stays on screen, and keeps working, while the new one builds in the background: no wait.
      // buildDollhouse swaps them; the old style's mesh and textures go after that. Its markers go now: they lead to
      // the old style's points.
      this.leftovers.push({ mesh: oldMesh, points: old });
      this.dollhousePromise = null;
      for (const circle of this.dollhouseMarkers.children) circle.material.dispose();
      this.dollhouseMarkers.clear();
      this.current = target;
      this.updateTagVisibility(target);
      const model = await this.ensureDollhouse(true);
      if (this.tour !== tour) return; // a later switch took over, and frees all of this once its model is up
      if (model) this.updateDollhouseVisibility();
      else this.dropDollhouse();
      this.updateFloorButtons();
      this.releaseLeftovers();
      return;
    }

    this.dropDollhouse();
    this.backgroundDollhouseLater();
    const texture = this.bestTexture(target, { allowFull: false }) || this.bestTexture(target);
    const u = panoMaterial.uniforms;
    u.uTexB.value = texture;
    u.uDepthB.value = target.depth?.texture || emptyDepth;
    u.uHasDepthB.value = target.depth ? 1 : 0;
    u.uCenterB.value.copy(target.pos);
    u.uHeadingB.value = target.headingRad;
    u.uFloorB.value = target.floorPos.y;
    this.uploadNow(texture);
    this.uploadNow(target.depth?.texture);
    this.requestTier(target, 'medium');
    this.requestTier(target, 'image');
    // Standing still, the two photos simply cross-fade; old textures are freed once the new one has taken over.
    this.transition = { from: here, to: target, start: performance.now(), duration: STYLE_FADE_MS, useMesh: false, fills: [],
      onDone: () => {
        this.retire(old);
        this.releaseLeftovers();
      } };
    this.markers.visible = false;
    this.cursor.visible = false;
  }

  /** Frees a switched-away style's textures. Loads of its points still in flight free themselves (see retired). */
  retire(points) {
    for (const p of points) {
      this.retired.add(p);
      for (const tier of ['image', 'medium', 'preview']) {
        const texture = p.tex?.[tier];
        if (!texture) continue;
        this.textures.delete(this.tierFile(p, tier));
        this.unbindTexture(texture);
        disposeTexture(texture);
      }
      p.tex = null;
      if (p.dollhouseTex) {
        this.unbindTexture(p.dollhouseTex);
        disposeTexture(p.dollhouseTex);
        p.dollhouseTex = null;
      }
      p.dollhouseTexture?.then((texture) => {
        this.unbindTexture(texture);
        disposeTexture(texture);
      });
      this.unbindTexture(p.depth?.texture);
      disposeTexture(p.depth?.texture);
    }
    this.uploadQueue = this.uploadQueue.filter((texture) => !texture.userData.disposed);
  }

  /** Frees what earlier style switches left for later (see setStyle). */
  releaseLeftovers() {
    for (const { mesh, points } of this.leftovers.splice(0)) {
      mesh?.traverse((object) => object.geometry?.dispose());
      this.retire(points);
    }
  }

  /** Takes the scene mesh out of the scene and returns it. dispose false: the caller frees it later. */
  dropSceneMesh(dispose = true) {
    // A mesh still loading stops: its worker would hold another copy of a big mesh for nothing.
    clearTimeout(this.meshTimer);
    this.meshTimer = null;
    this.pendingMeshFile = null;
    this.meshAbort?.abort();
    const mesh = this.transitionMesh;
    if (!mesh) return null;
    this.scene.remove(mesh);
    if (dispose) mesh.traverse((object) => object.geometry?.dispose());
    this.transitionMesh = null;
    this.cursorTargets = null;
    this.proxyGeometry = null;
    this.skySphere = null;
    return mesh;
  }

  dropDollhouse() {
    if (this.dollhouse) {
      this.scene.remove(this.dollhouse);
      disposeTree(this.dollhouse);
    }
    for (const circle of this.dollhouseMarkers.children) circle.material.dispose();
    this.dollhouseMarkers.clear();
    this.dollhouse = null;
    this.dollhousePromise = null;
    this.dollhouseUsesPreview = false;
  }

  // --- share ---------------------------------------------------------------------------------

  /** The address of this view: the point, and in 360 the direction and zoom (#Kitchen_1&h=212.5&p=-8.0&z=0.80). */
  viewHash() {
    if (!this.current) return '';
    const point = this.isOverview() ? this.nearestPoint(this.controls.target, this.dollhouseFloor) || this.current : this.current;
    let hash = `#${encodeURIComponent(point.id)}`;
    if (this.mode !== 'pano') {
      const forward = this.viewForward(), yaw = THREE.MathUtils.radToDeg(Math.atan2(-forward.x, -forward.z));
      return hash + `&v=${this.mode}&h=${((yaw % 360 + 360) % 360).toFixed(1)}`;
    }
    const degrees = (radians) => THREE.MathUtils.radToDeg(radians);
    hash += `&h=${(((degrees(this.yaw) % 360) + 360) % 360).toFixed(1)}&p=${degrees(this.pitch).toFixed(1)}`;
    if (Math.abs(this.zoom - 1) > 0.005) hash += `&z=${this.zoom.toFixed(2)}`;
    return hash;
  }

  /** Once the view has been still for a moment the address bar follows it, so copying the address shares this view. */
  updateViewHash(now) {
    if (this.mode !== 'pano' || !this.current || this.transition || this.fly || this.guided || now - this.lastInteraction < 600) return;
    const key = `${this.current.id}|${this.yaw}|${this.pitch}|${this.zoom}`;
    if (key === this.hashKey) return;
    this.hashKey = key;
    const hash = this.viewHash();
    if (hash !== location.hash) history.replaceState(null, '', hash);
  }

  async share() {
    const hash = this.viewHash();
    if (hash) history.replaceState(null, '', hash);
    const url = location.href;
    try {
      // Phones get the system share sheet; elsewhere the link goes to the clipboard.
      if (navigator.share && matchMedia('(pointer: coarse)').matches) {
        await navigator.share({ title: document.title, url });
        return;
      }
      await navigator.clipboard.writeText(url);
      this.toast('Link to this view copied');
    } catch (error) {
      if (error?.name === 'AbortError') return; // the share sheet was closed
      // No clipboard (plain http, or a browser that refuses): show the link to copy by hand.
      this.toast(`Copy this link: ${url}`, 10000);
    }
  }

  toast(text, ms = 2500) {
    const toast = $('toast');
    toast.textContent = text;
    toast.hidden = false;
    clearTimeout(this.toastTimer);
    this.toastTimer = setTimeout(() => { toast.hidden = true; }, ms);
  }

  // --- first visit ---------------------------------------------------------------------------

  /** How to look around and move, shown once per browser until the visitor drags or clicks. */
  showHint() {
    try {
      if (localStorage.getItem('panoHintSeen')) return;
    } catch {
      // Storage blocked: show it anyway.
    }
    const touch = matchMedia('(pointer: coarse)').matches;
    $('hint').textContent = `Drag to look around · ${touch ? 'Tap' : 'Click'} a circle to move`;
    $('hint').hidden = false;
    this.hintTimer = setTimeout(() => this.hideHint(), HINT_MS);
  }

  hideHint() {
    if ($('hint').hidden) return;
    $('hint').hidden = true;
    clearTimeout(this.hintTimer);
    try {
      localStorage.setItem('panoHintSeen', '1');
    } catch {
      // Storage blocked: the hint comes back next visit.
    }
  }

  // --- measure -------------------------------------------------------------------------------
  // Two clicks in 360 give the distance between two spots. They come from surfaceHit(): the scene mesh where there is
  // one (within a centimetre of the level after the web build's simplification), the panorama's depth elsewhere.

  toggleMeasure(on = !this.measure) {
    if (!!this.measure === on) return;
    if (on) {
      if (this.mode !== 'pano' || !this.current) return;
      this.stopGuided();
      const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
        new THREE.LineBasicMaterial({ color: 0xffffff, depthTest: false, depthWrite: false, transparent: true }));
      line.renderOrder = 3;
      line.frustumCulled = false;
      line.visible = false;
      const ends = [0, 1].map(() => {
        const ring = this.makeCircle(MEASURE_END_RADIUS, 1, 'cursor');
        ring.renderOrder = 3;
        ring.visible = false;
        return ring;
      });
      this.scene.add(line, ...ends);
      const label = document.createElement('div');
      label.className = 'measure-label hidden';
      $('overlay').appendChild(label);
      this.measure = { spots: [], line, ends, label, length: 0, middle: new THREE.Vector3() };
      this.toast(`${matchMedia('(pointer: coarse)').matches ? 'Tap' : 'Click'} two spots to measure between them`, 3500);
    } else {
      const m = this.measure;
      this.scene.remove(m.line, ...m.ends);
      m.line.geometry.dispose();
      m.line.material.dispose();
      for (const ring of m.ends) ring.material.dispose();
      m.label.remove();
      this.measure = null;
    }
    $('btn-measure').classList.toggle('active', !!this.measure);
    $('btn-measure').setAttribute('aria-pressed', String(!!this.measure));
    this.markDirty();
  }

  /** Arriving somewhere else starts over: the spots were picked on what the last point could see. */
  clearMeasure() {
    if (!this.measure) return;
    this.measure.spots = [];
    for (const ring of this.measure.ends) ring.visible = false;
    this.markDirty();
  }

  measureClick() {
    const surface = this.surfaceHit();
    if (!surface) return;
    const m = this.measure;
    if (m.spots.length === 2) this.clearMeasure();
    const ring = m.ends[m.spots.length];
    m.spots.push(surface.hit.clone());
    ring.position.copy(surface.hit).addScaledVector(surface.normal, 0.01);
    ring.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), surface.normal);
    ring.visible = true;
    this.markDirty();
  }

  /** Each frame: the line between the two spots, or from the first one to the cursor while the second is chosen. */
  updateMeasure() {
    const m = this.measure;
    if (!m) return;
    const a = m.spots[0];
    const b = m.spots[1] || (this.cursor.visible ? this.cursor.position : null);
    m.line.visible = !!(a && b) && this.mode === 'pano' && !this.transition;
    for (const ring of m.ends) ring.visible &&= this.mode === 'pano' && !this.transition;
    if (!m.line.visible) {
      m.length = 0;
      return;
    }
    const position = m.line.geometry.attributes.position;
    position.setXYZ(0, a.x, a.y, a.z);
    position.setXYZ(1, b.x, b.y, b.z);
    position.needsUpdate = true;
    m.length = a.distanceTo(b);
    m.middle.copy(a).lerp(b, 0.5);
    const text = formatLength(m.length);
    if (m.label.textContent !== text) m.label.textContent = text;
  }

  // --- guided tour ---------------------------------------------------------------------------
  // Play walks through every point from where you stand (see guidedOrder): a few seconds at each, turning slowly, then
  // it faces the next point and walks there. Any press, wheel or key hands control back.

  /**
   * Every point once, starting here: always the nearest next, but a room is finished before the next one and a floor
   * before the next floor. The order Unreal writes the points in follows the capture, and hopped between rooms.
   */
  guidedOrder(start) {
    const left = new Set(this.points.values());
    const order = [];
    for (let at = start; at;) {
      order.push(at);
      left.delete(at);
      let next = null;
      let best = Infinity;
      for (const p of left) {
        const cost = p.pos.distanceTo(at.pos) + (p.room !== at.room ? GUIDED_ROOM_CHANGE : 0)
          + (p.floor !== at.floor ? GUIDED_FLOOR_CHANGE : 0);
        if (cost < best) {
          best = cost;
          next = p;
        }
      }
      at = next;
    }
    return order;
  }

  toggleGuided() {
    if (this.guided) this.stopGuided();
    else this.startGuided();
  }

  async startGuided() {
    if (this.guided || !this.current) return;
    this.toggleMeasure(false);
    this.hideHint();
    const guided = this.guided = { tour: this.tour, panning: false };
    this.updateGuidedUi();
    const alive = () => this.guided === guided && this.tour === guided.tour;
    if (this.mode !== 'pano') {
      await this.setMode('pano');
      await this.until(() => !alive() || (this.mode === 'pano' && !this.fly));
    }
    const order = this.guidedOrder(this.current);
    let index = 0;
    while (alive()) {
      guided.panning = !REDUCED_MOTION;
      await this.sleep(GUIDED_DWELL_MS);
      guided.panning = false;
      if (!alive() || ++index >= order.length) break;
      const next = order[index];
      // Across the house or to another floor it jumps; a walk that long would only blur.
      const walk = next.floor === this.current.floor && next.pos.distanceTo(this.current.pos) < GUIDED_WALK_MAX;
      if (walk) await this.turnTo(next.pos, GUIDED_TURN_MS * MOTION);
      if (!alive()) break;
      await this.show(next, walk);
      await this.until(() => !alive() || (this.current === next && !this.transition), 20000);
    }
    if (this.guided === guided) this.stopGuided();
  }

  stopGuided() {
    if (!this.guided) return;
    this.guided = null;
    this.viewAnim?.resolve();
    this.viewAnim = null;
    this.updateGuidedUi();
  }

  updateGuidedUi() {
    const button = $('btn-tour');
    const playing = !!this.guided;
    button.classList.toggle('active', playing);
    button.setAttribute('aria-pressed', String(playing));
    button.dataset.tip = playing ? 'Stop tour' : 'Guided tour';
    button.setAttribute('aria-label', button.dataset.tip);
  }

  /** Turns the 360 view to face a position, level with the horizon. Resolves when the turn is done or cut short. */
  turnTo(position, duration) {
    this.viewAnim?.resolve();
    const toYaw = Math.atan2(-(position.x - this.camera.position.x), -(position.z - this.camera.position.z));
    // The short way round.
    const delta = THREE.MathUtils.euclideanModulo(toYaw - this.yaw + Math.PI, Math.PI * 2) - Math.PI;
    return new Promise((resolve) => {
      this.viewAnim = { fromYaw: this.yaw, toYaw: this.yaw + delta, fromPitch: this.pitch, toPitch: 0,
        start: performance.now(), duration, resolve };
    });
  }

  sleep(ms) { return new Promise((resolve) => setTimeout(resolve, ms)); }

  /** Resolves once a condition holds (checked every 50 ms), or after timeoutMs whatever it says. */
  async until(condition, timeoutMs = 10000) {
    const end = performance.now() + timeoutMs;
    while (!condition() && performance.now() < end) await this.sleep(50);
  }

  // --- compass -------------------------------------------------------------------------------

  /** A dial with a tick every 5 degrees; the triangle marks north and the text shows the heading you face. */
  buildCompass() {
    const dial = $('compass-dial');
    const ns = 'http://www.w3.org/2000/svg';
    for (let a = 0; a < 360; a += 5) {
      const major = a % 45 === 0;
      const r = (a * Math.PI) / 180;
      const line = document.createElementNS(ns, 'line');
      const inner = major ? 38 : 41;
      line.setAttribute('x1', (Math.sin(r) * inner).toFixed(2));
      line.setAttribute('y1', (-Math.cos(r) * inner).toFixed(2));
      line.setAttribute('x2', (Math.sin(r) * 45).toFixed(2));
      line.setAttribute('y2', (-Math.cos(r) * 45).toFixed(2));
      if (major) line.classList.add('major');
      dial.appendChild(line);
    }
    const north = document.createElementNS(ns, 'path');
    north.setAttribute('d', 'M0 -36 L-4.5 -28 L4.5 -28 Z');
    dial.appendChild(north);
    this.northHeading = Number(this.tour.northHeading) || 0; // Unreal yaw that counts as north (default +X)
  }

  updateCompass() {
    const f = this.viewForward();
    // three (x, z) -> Unreal (x = -z, y = x); from +X towards +Y is clockwise seen from above, like a bearing.
    const bearing = ((THREE.MathUtils.radToDeg(Math.atan2(f.x, -f.z)) - this.northHeading) % 360 + 360) % 360;
    const rounded = Math.round(bearing) % 360;
    if (rounded === this.lastBearing) return;
    this.lastBearing = rounded;
    $('compass-dial').setAttribute('transform', `rotate(${-bearing})`);
    const cardinal = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'][Math.round(bearing / 45) % 8];
    $('compass-text').textContent = `${rounded}° ${cardinal}`;
  }

  // --- tags and room labels ------------------------------------------------------------------

  /**
   * Tags (Matterport's Mattertags) come from Pano Tag actors placed in Unreal: a disc on a thin stem that opens a
   * card with a title, a description and optional media. Room labels come from the capture points' Room Name and
   * show in the dollhouse and the plan.
   */
  buildOverlay() {
    const overlay = $('overlay');
    const stems = $('stems');
    const points = [...this.points.values()];
    const nearestFloor = (pos) => points.reduce((best, p) => (p.pos.distanceTo(pos) < best.d ? { d: p.pos.distanceTo(pos), f: p.floor } : best), { d: Infinity, f: 0 }).f;

    this.tags = (this.tour.tags || []).filter((t) => t.position).map((t) => {
      const anchor = toThree(t.position.x, t.position.y, t.position.z);
      const s = t.stem || { x: 0, y: 0, z: 1 };
      const direction = new THREE.Vector3(s.y, s.z, -s.x);
      if (!isFiniteVector(direction) || direction.lengthSq() < 1e-8) direction.set(0, 1, 0);
      const disc = anchor.clone().addScaledVector(direction.normalize(), (Number(t.stemLength) || 40) * CM);

      const holder = document.createElement('div');
      holder.className = 'tag-anchor hidden';
      const button = document.createElement('button');
      button.className = 'tag';
      button.style.setProperty('--tag-color', safeColor(t.color));
      button.setAttribute('aria-label', t.title || 'Tag');
      const tip = document.createElement('span');
      tip.className = 'tag-tip';
      tip.textContent = t.title || '';
      button.appendChild(tip);
      holder.appendChild(button);
      overlay.appendChild(holder);
      const stem = document.createElementNS('http://www.w3.org/2000/svg', 'line');
      stems.appendChild(stem);

      const tag = { data: t, anchor, disc, holder, button, stem, floor: nearestFloor(anchor), seen: true };
      button.addEventListener('click', (e) => {
        e.stopPropagation();
        this.openTag(tag);
      });
      return tag;
    });

    const rooms = new Map();
    for (const p of points) {
      if (!p.room) continue;
      const key = `${p.floor}|${p.room}`;
      if (!rooms.has(key)) rooms.set(key, { room: p.room, floor: p.floor, sum: new THREE.Vector3(), n: 0 });
      const r = rooms.get(key);
      r.sum.add(p.floorPos);
      r.n++;
    }
    this.roomLabels = [...rooms.values()].map(({ room, floor, sum, n }) => {
      const el = document.createElement('div');
      el.className = 'room-label hidden';
      el.textContent = room;
      overlay.appendChild(el);
      return { el, floor, key: `${floor}|${room}`, pos: sum.divideScalar(n).add(new THREE.Vector3(0, 0.05, 0)) };
    });

    $('tag-card-close').onclick = () => this.closeTag();
  }

  /** Which tags the current point can see (from its depth), worked out once per arrival. */
  updateTagVisibility(point) {
    for (const tag of this.tags) tag.seen = !point.depth || sees(point, tag.disc, 0.25);
  }

  openTag(tag) {
    if (this.openedTag === tag) return this.closeTag();
    this.closeTag();
    const t = tag.data;
    $('tag-card-title').textContent = t.title || '';
    const text = $('tag-card-text');
    text.textContent = t.description || '';
    const long = (t.description || '').length > 160;
    text.classList.toggle('clamped', long);
    const more = $('tag-card-more');
    more.hidden = !long;
    more.textContent = 'View more';
    more.onclick = () => {
      const clamped = text.classList.toggle('clamped');
      more.textContent = clamped ? 'View more' : 'View less';
      this.positionCard();
    };
    const link = $('tag-card-link');
    const href = safeUrl(t.link, this.baseUrl);
    link.hidden = !href;
    if (href) {
      link.href = href;
      link.title = t.linkLabel || 'Open link';
    }
    const media = $('tag-card-media');
    media.replaceChildren();
    const element = mediaElement(t.media, this.baseUrl);
    if (element) {
      media.appendChild(element);
      element.addEventListener('load', () => this.positionCard(), { once: true });
    }
    $('tag-card').hidden = false;
    tag.button.classList.add('open');
    this.openedTag = tag;
    this.positionCard();
  }

  closeTag() {
    if (!this.openedTag) return;
    $('tag-card').hidden = true;
    $('tag-card-media').replaceChildren(); // stops any video
    this.openedTag.button.classList.remove('open');
    this.openedTag = null;
  }

  /** Beside its disc, like Matterport: to the right when there is room, otherwise to the left. */
  positionCard() {
    const tag = this.openedTag;
    if (!tag?.screen) return;
    const card = $('tag-card');
    const w = card.offsetWidth, h = card.offsetHeight;
    let x = tag.screen.x + 26;
    if (x + w > innerWidth - 16) x = tag.screen.x - 26 - w;
    x = THREE.MathUtils.clamp(x, 16, Math.max(16, innerWidth - w - 16));
    const y = THREE.MathUtils.clamp(tag.screen.y - 40, 16, Math.max(16, innerHeight - h - 70));
    card.style.transform = `translate(${Math.round(x)}px, ${Math.round(y)}px)`;
  }

  updateOverlay() {
    const w = innerWidth, h = innerHeight;
    const v = new THREE.Vector3();
    const project = (p) => {
      v.copy(p).project(this.camera);
      if (v.z < -1 || v.z > 1 || Math.abs(v.x) > 1.2 || Math.abs(v.y) > 1.2) return null;
      return { x: (v.x + 1) * 0.5 * w, y: (1 - v.y) * 0.5 * h };
    };
    const inPano = this.mode === 'pano' && !this.transition && !this.fly && this.current;
    const overview = this.isOverview() && !this.fly;

    for (const tag of this.tags) {
      let visible = inPano ? tag.floor === this.current.floor && tag.seen : overview && tag.floor === this.dollhouseFloor;
      const disc = visible && project(tag.disc);
      const anchor = disc && project(tag.anchor);
      visible = !!(disc && anchor);
      tag.holder.classList.toggle('hidden', !visible);
      tag.stem.style.display = visible ? '' : 'none';
      tag.screen = visible ? disc : null;
      if (!visible) continue;
      tag.holder.style.transform = `translate(${disc.x.toFixed(1)}px, ${disc.y.toFixed(1)}px)`;
      tag.stem.setAttribute('x1', anchor.x.toFixed(1));
      tag.stem.setAttribute('y1', anchor.y.toFixed(1));
      tag.stem.setAttribute('x2', disc.x.toFixed(1));
      tag.stem.setAttribute('y2', disc.y.toFixed(1));
    }

    // Stair prompts, only while standing still in 360.
    const showPrompts = !!(inPano && this.floorPrompts?.length);
    if (showPrompts !== this.floorPromptsShown) {
      this.floorPromptsShown = showPrompts;
      $('floor-prompts').hidden = !showPrompts;
    }
    for (const prompt of this.floorPrompts || []) {
      const at = showPrompts && prompt.seen && project(prompt.spot);
      prompt.badge.classList.toggle('hidden', !at);
      if (at) prompt.badge.style.transform = `translate(${at.x.toFixed(1)}px, ${at.y.toFixed(1)}px)`;
    }

    for (const label of this.roomLabels) {
      const at = overview && label.floor === this.dollhouseFloor && project(label.pos);
      label.el.classList.toggle('hidden', !at);
      if (at) label.el.style.transform = `translate(${at.x.toFixed(1)}px, ${at.y.toFixed(1)}px) translate(-50%, -50%)`;
    }

    if (this.measure) {
      const at = this.measure.length > 0 && project(this.measure.middle);
      this.measure.label.classList.toggle('hidden', !at);
      if (at) this.measure.label.style.transform = `translate(${at.x.toFixed(1)}px, ${at.y.toFixed(1)}px) translate(-50%, -150%)`;
    }

    if (this.openedTag) {
      if (this.openedTag.screen) this.positionCard();
      else this.closeTag(); // walked away, changed mode, or it left the screen
    }
  }

  // --- frame ---------------------------------------------------------------------------------

  frame(force = true) {
    if (this.contextLost) return;
    if (!force && document.hidden) return;
    const u = panoMaterial.uniforms;
    const inPano = this.mode === 'pano' || (this.mode === 'plan' && !this.plan3d);
    const now = performance.now();
    const dt = Math.min((now - (this.lastFrame ?? now)) / 1000, 0.1);
    this.lastFrame = now;

    let controlsMoved = false;
    if (this.fly) {
      const t = Math.min((now - this.fly.start) / this.fly.duration, 1);
      this.fly.progress = t;
      const e = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
      this.camera.position.lerpVectors(this.fly.fromPos, this.fly.toPos, e);
      this.camera.lookAt(new THREE.Vector3().lerpVectors(this.fly.fromLook, this.fly.toLook, e));
      if (this.fly.toFov !== this.fly.fromFov) {
        // The lens narrows into the plan and widens back out: the model reads as a drawn plan from above.
        this.camera.fov = THREE.MathUtils.lerp(this.fly.fromFov, this.fly.toFov, e);
        this.camera.updateProjectionMatrix();
      }
      if (t >= 1) {
        const done = this.fly.onDone;
        this.fly = null;
        this.lastInteraction = now;
        done?.();
      }
      this.dirty = true;
    } else if (this.isOverview()) {
      controlsMoved = !!this.controls.update();
      if (controlsMoved) {
        this.lastInteraction = now;
        this.dirty = true;
      }
    }

    if (!controlsMoved) this.pumpUploads(now);

    // Swap in sharper copies once they're on the GPU (the upload queue gets them there while the view is idle).
    // Flying back from the dollhouse, the pano on screen is the destination's, not the current point's.
    const panoPoint = this.fly?.panoPoint || this.current;
    if (panoPoint && !this.transition) {
      const best = this.bestTexture(panoPoint, { uploadedOnly: true }) || this.bestTexture(panoPoint);
      if (best && u.uTexA.value !== best) {
        u.uTexA.value = best;
        this.dirty = true;
      }
    } else if (this.transition) {
      const next = this.bestTexture(this.transition.to, { allowFull: false, uploadedOnly: true });
      if (next && u.uTexB.value !== next) {
        u.uTexB.value = next;
        this.transitionMaterial.uniforms.uTex1.value = next;
        this.dirty = true;
      }
    }

    if (this.transition) {
      const t = Math.min((now - this.transition.start) / this.transition.duration, 1);
      // Cubic ease: gentle start and stop, and the crossfade happens while moving fastest.
      const eased = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
      this.camera.position.lerpVectors(this.transition.from.pos, this.transition.to.pos, eased);
      const mix = THREE.MathUtils.smoothstep(eased, 0.15, 0.85);
      u.uMix.value = mix;
      if (this.transition.useMesh) {
        const w = this.transitionMaterial.uniforms.uWeight.value;
        w[0] = 1 - mix;
        w[1] = mix;
        this.transitionMaterial.uniforms.uCamPos.value.copy(this.camera.position);
      }
      if (t >= 1) {
        const { to, onDone, useMesh } = this.transition;
        this.transition = null;
        this.lastInteraction = now;
        if (useMesh) clearProjectiveSlots(this.transitionMaterial);
        this.setCurrent(to);
        onDone?.();
      }
      this.dirty = true;
    }

    // Pano mode drives the camera from yaw/pitch; the dollhouse and fly-ins set it directly.
    const showPano = inPano && !this.fly;
    if (this.viewAnim) {
      const turn = this.viewAnim;
      const t = Math.min((now - turn.start) / turn.duration, 1);
      const eased = t * t * (3 - 2 * t);
      this.yaw = THREE.MathUtils.lerp(turn.fromYaw, turn.toYaw, eased);
      this.pitch = THREE.MathUtils.lerp(turn.fromPitch, turn.toPitch, eased);
      if (t >= 1) {
        this.viewAnim = null;
        turn.resolve();
      }
      this.dirty = true;
    } else if (this.guided?.panning && showPano && !this.transition) {
      this.yaw += dt * THREE.MathUtils.degToRad(GUIDED_PAN_DEG_PER_S);
      this.dirty = true;
    } else if (this.inertia && showPano && !this.transition && !this.dragging) {
      this.yaw += this.inertia.vx * dt;
      this.pitch = THREE.MathUtils.clamp(this.pitch + this.inertia.vy * dt, -1.45, 1.45);
      const decay = Math.exp(-dt * 7);
      this.inertia.vx *= decay;
      this.inertia.vy *= decay;
      this.lastInteraction = now;
      if (Math.hypot(this.inertia.vx, this.inertia.vy) < 0.01) this.inertia = null;
      this.dirty = true;
    } else if (!showPano || this.transition) {
      this.inertia = null;
    }

    // Detect external mutations (e.g. scripted tests setting yaw/pitch/zoom directly) so idle skipping never serves stale frames.
    const stateKey = `${this.mode}|${this.current?.id || ''}|${this.yaw}|${this.pitch}|${this.zoom}|${this.camera.fov}|${this.camera.aspect}|`
      + `${this.dollhouseFloor}|${this.dollhouse?.uuid || ''}|${u.uTexA.value?.uuid || ''}|${u.uTexB.value?.uuid || ''}|`
      + `${this.pointerActive ? `${this.pointer.x},${this.pointer.y}` : 'none'}|${this.dragging ? 1 : 0}|${this.measure?.spots.length || 0}`;
    if (!force && !this.dirty && !controlsMoved && !this.cursorMoving && stateKey === this.lastRenderKey) {
      this.updateViewHash(now);
      return;
    }

    // Seen from far away (the plan camera sits a few hundred meters up) a fixed near plane would waste the depth
    // buffer and the floor would flicker against the ground grid beneath it.
    const lookAt = this.fly ? this.fly.toLook : this.controls.target;
    const near = this.mode === 'pano' && !this.fly ? 0.05 : THREE.MathUtils.clamp(this.camera.position.distanceTo(lookAt) * 0.02, 0.05, 20);
    if (Math.abs(near - this.camera.near) > this.camera.near * 0.05) {
      this.camera.near = near;
      this.camera.updateProjectionMatrix();
    }

    if (showPano) this.camera.rotation.set(this.pitch, this.yaw, 0);
    this.camera.updateMatrixWorld();
    const meshWalk = showPano && !!this.transition?.useMesh;
    // While walking on the mesh, the sky sphere replaces the full-screen pano entirely. Flying to or from the
    // dollhouse, the pano dissolves over the model instead of switching off.
    const flyPano = this.flyPanoOpacity();
    this.panoMesh.visible = (showPano && !meshWalk) || flyPano > 0.002;
    u.uOpacity.value = showPano ? 1 : flyPano;
    if (this.transitionMesh) this.transitionMesh.visible = meshWalk;
    if (meshWalk) this.skySphere.position.copy(this.camera.position);
    if (this.dollhouse) this.dollhouse.visible = !showPano;
    this.dollhouseMarkers.visible = this.isOverview() && !this.fly;

    // Hover feedback: grow the circle under the pointer, or show the surface cursor (skipped for touch pointers and drags).
    this.cursorMoving = false;
    if (this.current && !this.transition && this.mode === 'pano' && this.pointerActive && !this.isTouchPointer && showPano) {
      if (this.dragging) {
        if (this.cursor.visible) {
          this.cursor.visible = false;
          this.cursorTargetPos = null;
        }
      } else {
        const hoverKey = `${this.pointer.x},${this.pointer.y},${this.yaw},${this.pitch},${this.zoom},${this.current.id},${this.measure ? 1 : 0}`;
        if (hoverKey !== this.panoHoverKey) {
          this.panoHoverKey = hoverKey;
          const marker = this.measure ? null : this.hoveredMarker(this.markers);
          this.hoveredPanoMarker = marker;
          if (marker && marker !== this.hoverPrefetched) {
            // Hover intent: this is probably the next click, so its walk data jumps the queue.
            this.hoverPrefetched = marker;
            this.prefetchForWalk(marker, 5, { full: true });
          }
          for (const circle of this.markers.children) {
            const hot = circle.userData.point === marker;
            circle.scale.setScalar(circle.userData.baseScale * (hot ? 1.2 : 1));
            circle.material.uniforms.uOpacity.value = hot ? 1 : circle.userData.baseOpacity;
          }
          // Hidden while dragging the view, like Matterport; otherwise it glides to the surface instead of jumping.
          const surface = marker ? null : this.surfaceHit();
          if (surface) {
            this.cursorTargetPos = surface.hit.clone().addScaledVector(surface.normal, 0.015);
            this.cursorTargetRot = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), surface.normal);
            if (!this.cursor.visible) {
              this.cursor.position.copy(this.cursorTargetPos);
              this.cursor.quaternion.copy(this.cursorTargetRot);
            }
          } else {
            this.cursorTargetPos = null;
          }
          this.cursor.visible = !!surface;
          // Picking a spot to measure from needs a small ring; the walking cursor can cover a whole doorway up close.
          this.cursor.scale.setScalar(this.measure ? MEASURE_END_RADIUS / CURSOR_RADIUS : 1);
          $('stage').classList.toggle('pointing', !!marker);
        }
        if (this.cursor.visible && this.cursorTargetPos) {
          this.cursor.position.lerp(this.cursorTargetPos, 1 - Math.exp(-dt * 30));
          this.cursor.quaternion.slerp(this.cursorTargetRot, 1 - Math.exp(-dt * 18));
          if (this.cursor.position.distanceToSquared(this.cursorTargetPos) > 1e-6
            || this.cursor.quaternion.angleTo(this.cursorTargetRot) > 1e-3) {
            this.cursorMoving = true;
          }
        }
      }
    } else if (this.isOverview() && this.pointerActive && !this.isTouchPointer && !this.fly && !this.dragging && !this.controlsDragging && !controlsMoved) {
      const marker = this.hoveredMarker(this.dollhouseMarkers);
      for (const circle of this.dollhouseMarkers.children) circle.scale.setScalar(circle.userData.point === marker ? 1.25 : 1);
      // Raycast the model only when the pointer or the camera moved.
      const key = `${this.pointer.x},${this.pointer.y},${this.camera.position.x},${this.camera.position.y},${this.camera.position.z}`;
      if (key !== this.hoverKey) {
        this.hoverKey = key;
        const hits = marker || !this.dollhouse ? [] : this.dollhouseHits();
        this.setHoveredFloor(this.floorUnderPointer(hits));
        this.setHoveredRoom(hits.find((h) => h.object.userData.floor === this.dollhouseFloor)?.object.userData.room ?? null);
      }
      $('stage').classList.toggle('pointing', !!marker || this.hoveredFloor != null);
    } else if (this.isTouchPointer && this.cursor.visible) {
      this.cursor.visible = false;
    }

    this.updateMeasure();
    u.uCamPos.value.copy(this.camera.position);
    u.uInvProj.value.copy(this.camera.projectionMatrixInverse);
    u.uCamWorld.value.copy(this.camera.matrixWorld);
    this.renderer.render(this.scene, this.camera);
    this.updateCompass();
    this.updateOverlay();
    this.updateViewHash(now);
    this.lastRenderKey = stateKey;
    this.dirty = false;

    // The minimap's view cone follows the camera.
    if (this.lastYaw !== this.yaw || this.transition) {
      this.lastYaw = this.yaw;
      this.minimap.draw();
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Top-down floor plan with capture points, used for the minimap and the full plan view.

class PlanView {
  constructor(canvas, viewer, { compact }) {
    this.canvas = canvas;
    this.viewer = viewer;
    this.compact = compact;
    this.images = new Map();
    this.layout = null;
    canvas.addEventListener('click', (e) => this.click(e));
  }

  resize() {
    const ratio = Math.min(window.devicePixelRatio, 2);
    this.canvas.width = Math.max(1, Math.round(this.canvas.clientWidth * ratio));
    this.canvas.height = Math.max(1, Math.round(this.canvas.clientHeight * ratio));
    this.ratio = ratio;
  }

  planFor(floor) { return this.viewer.floors.get(floor)?.plan; }

  image(plan) {
    if (!this.images.has(plan.image)) {
      const img = new Image();
      img.onload = () => this.draw();
      img.src = this.viewer.url(plan.image);
      this.images.set(plan.image, img);
    }
    return this.images.get(plan.image);
  }

  /** Unreal XY (cm) -> canvas pixels. Plans have +Y to the right and +X up. */
  project(x, y) {
    const { plan, ox, oy, scale } = this.layout;
    return [ox + (y - plan.minY) * scale, oy + (plan.maxX - x) * scale];
  }

  draw() {
    const viewer = this.viewer;
    const current = viewer.current;
    const ctx = this.canvas.getContext('2d');
    const W = this.canvas.width;
    const H = this.canvas.height;
    ctx.clearRect(0, 0, W, H);
    if (!current) return;

    // A tour with depth draws its plan from the model and hides both canvases; drawing here would only download the image.
    const plan = viewer.plan3d ? null : this.planFor(current.floor);
    if (!plan) { this.layout = null; return; }

    const worldW = plan.maxY - plan.minY;
    const worldH = plan.maxX - plan.minX;
    const scale = Math.min(W / worldW, H / worldH);
    this.layout = { plan, scale, ox: (W - worldW * scale) / 2, oy: (H - worldH * scale) / 2 };

    const img = this.image(plan);
    if (img.complete && img.naturalWidth) {
      ctx.drawImage(img, this.layout.ox, this.layout.oy, worldW * scale, worldH * scale);
    }

    const r = (this.compact ? 4 : 7) * this.ratio;

    ctx.strokeStyle = 'rgba(255,255,255,0.25)';
    ctx.lineWidth = 1.5 * this.ratio;
    for (const p of viewer.points.values()) {
      if (p.floor !== current.floor) continue;
      for (const id of p.links) {
        const q = viewer.points.get(id);
        if (q.floor !== p.floor || q.id < p.id) continue;
        const [x1, y1] = this.project(p.position.x, p.position.y);
        const [x2, y2] = this.project(q.position.x, q.position.y);
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
      }
    }

    // View cone for the current point.
    const [cx, cy] = this.project(current.position.x, current.position.y);
    const heading = -viewer.yaw;
    const halfFov = viewer.horizontalFov() / 2;
    const reach = (this.compact ? 34 : 70) * this.ratio;
    const angle = (a) => [cx + Math.sin(a) * reach, cy - Math.cos(a) * reach];
    ctx.fillStyle = 'rgba(63,169,245,0.28)';
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    for (let i = 0; i <= 16; i++) ctx.lineTo(...angle(heading - halfFov + (2 * halfFov * i) / 16));
    ctx.closePath();
    ctx.fill();

    for (const p of viewer.points.values()) {
      if (p.floor !== current.floor) continue;
      const [x, y] = this.project(p.position.x, p.position.y);
      ctx.beginPath();
      ctx.arc(x, y, p === current ? r * 1.3 : r, 0, Math.PI * 2);
      ctx.fillStyle = p === current ? '#3fa9f5' : 'rgba(255,255,255,0.9)';
      ctx.fill();
      ctx.lineWidth = 2 * this.ratio;
      ctx.strokeStyle = 'rgba(0,0,0,0.6)';
      ctx.stroke();
    }
  }

  click(e) {
    if (!this.layout) return;
    const rect = this.canvas.getBoundingClientRect();
    const mx = (e.clientX - rect.left) * this.ratio;
    const my = (e.clientY - rect.top) * this.ratio;
    let best = null;
    let bestDistance = 18 * this.ratio;
    for (const p of this.viewer.points.values()) {
      if (p.floor !== this.viewer.current.floor) continue;
      const [x, y] = this.project(p.position.x, p.position.y);
      const d = Math.hypot(x - mx, y - my);
      if (d < bestDistance) { best = p; bestDistance = d; }
    }
    if (!best) return;
    if (!this.compact) {
      this.viewer.mode = 'pano';
      this.viewer.updateModeUi();
      this.viewer.show(best, false);
    } else {
      this.viewer.show(best, true);
    }
  }
}

// ---------------------------------------------------------------------------------------------

/**
 * tour.json "stairs" (linked walk teleports from Unreal) as { id, ends: [{ point, spot }] }: each end is a spot on the
 * floor and the capture point nearest to it. Only stairs between two floors are kept.
 */
function readStairs(list, points) {
  return (Array.isArray(list) ? list : []).map((stair) => ({
    id: stair.id,
    ends: (stair.ends || []).filter((end) => points.has(end.point) && end.position).map((end) => ({
      point: points.get(end.point),
      spot: toThree(end.position.x, end.position.y, end.floorZ ?? end.position.z),
    })),
  })).filter((stair) => new Set(stair.ends.map((end) => end.point.floor)).size > 1);
}

function fetchBlobNow(url) {
  return fetch(url).then((response) => {
    if (!response.ok) throw new Error(`HTTP ${response.status}: ${url}`);
    return response.blob();
  });
}

/** A tour.json's files of the given kinds (preview, depth, ...) as absolute URLs, nearest to a position first. */
function tourFiles(tour, baseUrl, near, kinds) {
  const distance = (p) => (near ? Math.hypot(p.position.x - near.x, p.position.y - near.y, p.position.z - near.z) : 0);
  return [...(tour.points || [])].sort((a, b) => distance(a) - distance(b))
    .flatMap((p) => kinds.map((kind) => p[kind]).filter(Boolean).map((file) => new URL(file, baseUrl).href));
}

/**
 * <id>_depth.png (24-bit millimeters) -> a half-float copy at full resolution for the GPU visibility tests, and meters
 * at half resolution for the CPU (each cell keeps the nearest of its four texels, so occluders never shrink).
 * Runs in a worker (see decodeDepthBlob); kept free of outside references so it can be sent there as source.
 */
function decodeDepth(rgba, w, h, maxWidth = 0) {
  let dw = w, dh = h, full;
  if (maxWidth > 0 && w > maxWidth) {
    // Downsample depth on mobile using nearest non-zero value per block so occluders never shrink.
    const step = Math.ceil(w / maxWidth);
    dw = Math.max(2, Math.floor(w / step));
    dh = Math.max(2, Math.floor(h / step));
    full = new Float32Array(dw * dh);
    for (let y = 0; y < dh; y++) {
      const y0 = y * step;
      for (let x = 0; x < dw; x++) {
        const x0 = x * step;
        let nearest = 0;
        for (let dy = 0; dy < step; dy++) {
          const row = (y0 + dy) * w;
          for (let dx = 0; dx < step; dx++) {
            const j = (row + x0 + dx) * 4;
            const d = (rgba[j] * 65536 + rgba[j + 1] * 256 + rgba[j + 2]) * 0.001;
            if (d > 0 && (nearest === 0 || d < nearest)) nearest = d;
          }
        }
        full[y * dw + x] = nearest;
      }
    }
  } else {
    const n = w * h;
    full = new Float32Array(n);
    for (let i = 0, j = 0; i < n; i++, j += 4) full[i] = (rgba[j] * 65536 + rgba[j + 1] * 256 + rgba[j + 2]) * 0.001;
  }
  const n = dw * dh;
  const bits = new Uint32Array(full.buffer);
  const halves = new Uint16Array(n);
  for (let i = 0; i < n; i++) {
    const x = bits[i];
    const exponent = ((x >>> 23) & 0xff) - 112; // rebias 127 -> 15
    halves[i] = exponent <= 0 ? 0 : exponent >= 31 ? 0x7bff : (exponent << 10) | ((x >>> 13) & 0x3ff);
  }
  const cw = dw >> 1, ch = dh >> 1;
  const meters = new Float32Array(cw * ch);
  for (let y = 0; y < ch; y++) {
    const r0 = 2 * y * dw, r1 = r0 + dw;
    for (let x = 0; x < cw; x++) {
      const a = full[r0 + 2 * x], b = full[r0 + 2 * x + 1], c = full[r1 + 2 * x], d = full[r1 + 2 * x + 1];
      let nearest = 0;
      if (a > 0) nearest = a;
      if (b > 0 && (nearest === 0 || b < nearest)) nearest = b;
      if (c > 0 && (nearest === 0 || c < nearest)) nearest = c;
      if (d > 0 && (nearest === 0 || d < nearest)) nearest = d;
      meters[y * cw + x] = nearest;
    }
  }
  return { w: dw, h: dh, halves, cw, ch, meters };
}

/**
 * Dollhouse grouping (see TourViewer.buildMeshDollhouse). Each triangle goes to the set of its `slots` nearest capture
 * points, mostly by horizontal distance and preferring the floor the triangle sits on. Grouping by that whole set, not
 * just the nearest, keeps the blend continuous: crossing into the next group only swaps the 4th-nearest pano, whose
 * weight is already tiny. Groups are split by the nearest point as well, so a part's owner (its floor, its room for the
 * hover highlight) is the nearest point of every triangle in it. Triangles out of reach, outside their floor's cover mask, entirely above the cut, or
 * ceilings seen from below go nowhere.
 * Returns { groups: [{ owner, slots, indices }] } with point indices and a Uint32Array of vertex indices per group, and
 * faceGroup: the group of each triangle (0xffffffff for none). A generator that yields its progress (0-1) now and then,
 * so it can also run in slices on the main thread; free of outside references so it can run in a worker.
 */
function* groupDollhouseTriangles({ positions, index, points, masks, slots, cut, reach, coverCell }) {
  const NONE = 0xffffffff, CHUNK = 16384;
  const n = points.length, triangles = Math.floor(index.length / 3);
  const px = points.map((p) => p.x), pz = points.map((p) => p.z), floorY = points.map((p) => p.floorY);
  const pointMask = points.map((p) => masks?.get(p.floor) || null);
  const covered = (mask, x, z) => {
    const i = Math.floor((x - mask.minX) / coverCell), j = Math.floor((z - mask.minZ) / coverCell);
    if (i < 0 || j < 0 || i >= mask.nx || j >= mask.nz) return false;
    // A wall's centroid can sit on the border of its room's cells: a covered neighbour counts too.
    for (let dj = -1; dj <= 1; dj++) {
      for (let di = -1; di <= 1; di++) {
        const cx = i + di, cz = j + dj;
        if (cx >= 0 && cz >= 0 && cx < mask.nx && cz < mask.nz && mask.covered[cz * mask.nx + cx]) return true;
      }
    }
    return false;
  };

  const faceGroup = new Uint32Array(triangles).fill(NONE);
  const keys = new Map();
  const groups = [];
  const nd = new Float64Array(slots), ni = new Int32Array(slots), sorted = new Int32Array(slots);
  const order = new Int32Array(slots), seeded = new Int32Array(n).fill(-1);
  let seeds = 0;
  for (let t = 0; t < triangles; t++) {
    if (t % CHUNK === 0) yield 0.9 * t / triangles;
    const i0 = index[3 * t] * 3, i1 = index[3 * t + 1] * 3, i2 = index[3 * t + 2] * 3;
    const ax = positions[i0], ay = positions[i0 + 1], az = positions[i0 + 2];
    const bx = positions[i1], by = positions[i1 + 1], bz = positions[i1 + 2];
    const cx = positions[i2], cy = positions[i2 + 1], cz = positions[i2 + 2];
    const mx = (ax + bx + cx) / 3, my = (ay + by + cy) / 3, mz = (az + bz + cz) / 3;

    // This loop runs triangles x points times. Consecutive triangles are mostly neighbours (the scene mesh's index is
    // in bounds-tree order), so the previous triangle's points go first: once the slots are full, a point whose
    // horizontal distance alone is past the last slot is skipped before the square root (the floor penalty only adds).
    let count = 0, worst = Infinity, worst2 = Infinity;
    for (let s = 0; s < seeds; s++) order[s] = ni[s];
    for (let o = 0; o < seeds + n; o++) {
      const p = o < seeds ? order[o] : o - seeds;
      if (o >= seeds && seeded[p] === t) continue;
      seeded[p] = t;
      const dx = mx - px[p], dz = mz - pz[p];
      const h2 = dx * dx + dz * dz;
      if (h2 >= worst2) continue;
      const dy = my - floorY[p];
      const d = Math.sqrt(h2) + (dy < -0.3 || dy > cut + 0.5 ? 10 : 0);
      if (d >= worst) continue;
      let k = count < slots ? count++ : count - 1;
      for (; k > 0 && nd[k - 1] > d; k--) {
        nd[k] = nd[k - 1];
        ni[k] = ni[k - 1];
      }
      nd[k] = d;
      ni[k] = p;
      if (count === slots) {
        worst = nd[slots - 1];
        worst2 = worst * worst;
      }
    }
    seeds = count;
    if (!count || nd[0] > reach) continue;
    const owner = ni[0];
    if (pointMask[owner] && !covered(pointMask[owner], mx, mz)) continue;
    // Entirely above the cut: skip. Straddling it: keep, the shader clips the rest.
    if (Math.min(ay, by, cy) > floorY[owner] + cut) continue;
    const e1x = bx - ax, e1y = by - ay, e1z = bz - az, e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
    const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    const length = Math.sqrt(nx * nx + ny * ny + nz * nz);
    if (length * length < 1e-12) continue;
    if (ny / length < -0.7 && my > floorY[owner] + 1.2) continue; // ceilings seen from below

    for (let s = 0; s < count; s++) {
      let k = s;
      for (; k > 0 && sorted[k - 1] > ni[s]; k--) sorted[k] = sorted[k - 1];
      sorted[k] = ni[s];
    }
    // The nearest point is part of the key too, so every part belongs to one point (its floor, its room).
    let key = owner + 1;
    for (let s = 0; s < count; s++) key = key * (n + 1) + sorted[s] + 1;
    let id = keys.get(key);
    if (id === undefined) {
      id = groups.length;
      keys.set(key, id);
      groups.push({ owner, slots: Array.from(ni.subarray(0, count)), count: 0 });
    }
    faceGroup[t] = id;
    groups[id].count++;
  }

  for (const group of groups) {
    group.indices = new Uint32Array(group.count * 3);
    group.count = 0;
    group.min = [Infinity, Infinity, Infinity];
    group.max = [-Infinity, -Infinity, -Infinity];
  }
  for (let t = 0; t < triangles; t++) {
    if (t % (CHUNK * 4) === 0) yield 0.9 + 0.1 * t / triangles;
    const id = faceGroup[t];
    if (id === NONE) continue;
    const group = groups[id];
    for (let v = 3 * t; v < 3 * t + 3; v++) {
      const vertex = index[v];
      group.indices[group.count++] = vertex;
      for (let axis = 0; axis < 3; axis++) {
        const value = positions[vertex * 3 + axis];
        if (value < group.min[axis]) group.min[axis] = value;
        if (value > group.max[axis]) group.max[axis] = value;
      }
    }
  }
  return { groups: groups.map(({ owner, slots, indices, min, max }) => ({ owner, slots, indices, min, max })), faceGroup };
}
let dollhouseWorkerUrl = null;

// The bytes are numbers, not colors: no color management anywhere on the way.
const DEPTH_BITMAP_OPTIONS = { colorSpaceConversion: 'none', premultiplyAlpha: 'none' };
let depthWorker = null;
const depthJobs = new Map();

/** Decodes a depth map in a worker (OffscreenCanvas), or on the main thread where workers can't. */
async function decodeDepthBlob(blob, maxWidth = 0) {
  if (depthWorker === null && typeof Worker !== 'undefined' && typeof OffscreenCanvas !== 'undefined') {
    try {
      const source = `${decodeDepth.toString()}
        let canvas = null, ctx = null;
        self.onmessage = async ({ data: { id, blob, maxWidth } }) => {
          try {
            const bitmap = await createImageBitmap(blob, ${JSON.stringify(DEPTH_BITMAP_OPTIONS)});
            if (!canvas) {
              canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
              ctx = canvas.getContext('2d', { willReadFrequently: true });
            } else if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
              canvas.width = bitmap.width;
              canvas.height = bitmap.height;
            }
            ctx.drawImage(bitmap, 0, 0);
            const rgba = ctx.getImageData(0, 0, bitmap.width, bitmap.height).data;
            const bw = bitmap.width, bh = bitmap.height;
            bitmap.close();
            const result = decodeDepth(rgba, bw, bh, maxWidth);
            self.postMessage({ id, result }, [result.halves.buffer, result.meters.buffer]);
          } catch (error) {
            self.postMessage({ id, error: String(error) });
          }
        };`;
      depthWorker = new Worker(URL.createObjectURL(new Blob([source], { type: 'text/javascript' })));
      depthWorker.onmessage = ({ data }) => {
        const job = depthJobs.get(data.id);
        depthJobs.delete(data.id);
        if (data.error) job?.reject(new Error(data.error));
        else job?.resolve(data.result);
      };
    } catch {
      depthWorker = false;
    }
  }
  if (depthWorker) {
    const id = depthJobs.size + Math.random();
    return new Promise((resolve, reject) => {
      depthJobs.set(id, { resolve, reject });
      depthWorker.postMessage({ id, blob, maxWidth });
    });
  }
  const bitmap = await decodeImageBitmap(blob, DEPTH_BITMAP_OPTIONS);
  const canvas = document.createElement('canvas');
  canvas.width = bitmap.width;
  canvas.height = bitmap.height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0);
  const bw = bitmap.width, bh = bitmap.height;
  if (typeof ImageBitmap !== 'undefined' && bitmap instanceof ImageBitmap) bitmap.close();
  return decodeDepth(ctx.getImageData(0, 0, bw, bh).data, bw, bh, maxWidth);
}

/**
 * scene.glb -> world-space float positions, the index in bounds-tree order, the tree (MeshBVH.serialize) and the
 * bounding sphere [x, y, z, r], or null for a file without a mesh. The dollhouse grouping relies on the tree's order
 * (see groupDollhouseTriangles). Runs in a worker (see decodeSceneMeshInWorker); free of outside references so it can
 * be sent there as source, with the libraries passed in.
 */
async function decodeSceneMesh(url, { THREE, GLTFLoader, MeshoptDecoder, MeshBVH }) {
  // Web builds compress the mesh with meshopt (see Tools/build_web_tour.py); plain exports load the same way.
  // Fetched whole, then parsed: three's own loader streams the body, and Chrome reported those downloads as
  // aborted (net::ERR_ABORTED) even when the mesh arrived intact.
  const response = await fetch(url);
  if (!response.ok) throw new Error(`HTTP ${response.status}: ${url}`);
  let positions, indexCopy, matrixWorld;
  {
    const gltf = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).parseAsync(await response.arrayBuffer(), new URL('./', url).href);
    gltf.scene.updateMatrixWorld(true);
    let node = null;
    gltf.scene.traverse((child) => { if (child.isMesh && !node) node = child; });
    if (!node) return null;
    // Compressed builds store positions as quantized integers with the scale on the node. Everything that uses the mesh
    // (raycasts, the dollhouse grouping, the projective shader) wants plain world-space floats.
    const source = node.geometry.getAttribute('position');
    positions = new Float32Array(source.count * 3);
    for (let i = 0; i < source.count; i++) {
      positions[i * 3] = source.getX(i);
      positions[i * 3 + 1] = source.getY(i);
      positions[i * 3 + 2] = source.getZ(i);
    }
    indexCopy = node.geometry.index.array.slice();
    matrixWorld = node.matrixWorld.clone();
    node.geometry.dispose();
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setIndex(new THREE.BufferAttribute(indexCopy, 1));
  if (!matrixWorld.equals(new THREE.Matrix4())) geometry.applyMatrix4(matrixWorld);
  geometry.computeBoundingSphere();
  const { center, radius } = geometry.boundingSphere;
  const { roots, index } = MeshBVH.serialize(new MeshBVH(geometry), { cloneBuffers: false });
  return { positions, index, roots, sphere: [center.x, center.y, center.z, radius] };
}

let sceneMeshWorkerUrl = null;

/**
 * Runs decodeSceneMesh in a module worker. Rejects with error.fromMesh set when the mesh itself failed (a missing or
 * broken file, which the main thread would fail on too); any other rejection means the worker couldn't run.
 */
async function decodeSceneMeshInWorker(url, signal) {
  if (!sceneMeshWorkerUrl) {
    const [three, gltf, meshopt, bvh] = await Promise.all(['three', 'three/addons/loaders/GLTFLoader.js',
      'three/addons/libs/meshopt_decoder.module.js', 'three-mesh-bvh'].map((specifier) => workerModuleUrl(specifier)));
    sceneMeshWorkerUrl ??= URL.createObjectURL(new Blob([`
      import * as THREE from '${three}';
      import { GLTFLoader } from '${gltf}';
      import { MeshoptDecoder } from '${meshopt}';
      import { MeshBVH } from '${bvh}';
      ${decodeSceneMesh.toString()}
      self.onmessage = async ({ data: { url } }) => {
        try {
          const result = await decodeSceneMesh(url, { THREE, GLTFLoader, MeshoptDecoder, MeshBVH });
          self.postMessage({ result }, result ? [result.positions.buffer, result.index.buffer, ...result.roots] : []);
        } catch (error) {
          self.postMessage({ error: String(error) });
        }
      };`], { type: 'text/javascript' }));
  }
  signal?.throwIfAborted();
  const worker = new Worker(sceneMeshWorkerUrl, { type: 'module' });
  return new Promise((resolve, reject) => {
    const finish = () => {
      worker.terminate();
      signal?.removeEventListener('abort', abort);
    };
    const abort = () => {
      finish();
      reject(signal.reason);
    };
    signal?.addEventListener('abort', abort);
    worker.onmessage = ({ data }) => {
      finish();
      if (data.error) reject(Object.assign(new Error(data.error), { fromMesh: true }));
      else resolve(data.result);
    };
    worker.onerror = (event) => {
      finish();
      reject(new Error(event.message || 'scene mesh worker failed to start'));
    };
    worker.postMessage({ url });
  });
}

// Static import and re-export statements at the start of a line, as Tools/check_viewer_sri.py finds them.
const MODULE_IMPORT = /^(\s*(?:(?:import|export)\s[^;'"]*?from|import)\s*)(['"])([^'"]+)\2/gm;
const workerModules = new Map();

/**
 * A blob URL a worker can import a CDN module from. Workers don't see the page's import map, so each module is fetched
 * with the map's integrity hash (a changed file is refused, as it is for the page) and its own imports are pointed at
 * blob URLs made the same way. These are modules viewer.js imports itself, so check_viewer_sri.py covers them.
 */
function workerModuleUrl(specifier, base = null) {
  const map = JSON.parse(document.querySelector('script[type="importmap"]').textContent);
  const imports = map.imports || {};
  let url = null;
  if (/^\.{0,2}\//.test(specifier)) url = base && new URL(specifier, base).href;
  else if (imports[specifier]) url = imports[specifier];
  else {
    const prefix = Object.keys(imports).filter((key) => key.endsWith('/') && specifier.startsWith(key))
      .sort((a, b) => b.length - a.length)[0];
    if (prefix) url = imports[prefix] + specifier.slice(prefix.length);
  }
  if (!url) return Promise.reject(new Error(`Cannot resolve module ${specifier}`));
  // An offline build (build_web_tour.py --offline) maps to ./vendor/: relative, and so are its integrity keys.
  url = new URL(url, document.baseURI).href;
  if (!workerModules.has(url)) {
    const made = (async () => {
      const integrity = Object.entries(map.integrity || {}).find(([key]) => new URL(key, document.baseURI).href === url)?.[1];
      if (!integrity) throw new Error(`No integrity hash for ${url}`);
      const response = await fetch(url, { integrity });
      if (!response.ok) throw new Error(`HTTP ${response.status}: ${url}`);
      const source = await response.text();
      const linked = new Map();
      for (const [, , , dependency] of source.matchAll(MODULE_IMPORT)) {
        if (!linked.has(dependency)) linked.set(dependency, workerModuleUrl(dependency, url));
      }
      for (const [dependency, promise] of linked) linked.set(dependency, await promise);
      const text = source.replace(MODULE_IMPORT, (match, head, quote, dependency) => `${head}${quote}${linked.get(dependency)}${quote}`);
      return URL.createObjectURL(new Blob([text], { type: 'text/javascript' }));
    })();
    workerModules.set(url, made);
    made.catch(() => workerModules.delete(url)); // a later load tries again
  }
  return workerModules.get(url);
}

/** Frees every mesh's geometry and material under an object (a dollhouse that is no longer shown). */
function disposeTree(root) {
  for (const texture of root.userData.coverTextures?.values() || []) texture.dispose();
  root.traverse((object) => {
    if (!object.isMesh) return;
    object.geometry.dispose();
    object.material.dispose();
  });
}

/** Tag colors come from tour.json: only plain hex colors get through. */
function safeColor(color) {
  return typeof color === 'string' && /^#[0-9a-f]{6}([0-9a-f]{2})?$/i.test(color) ? color : '#1f8a99';
}

/** Absolute http(s) URL, or null. Relative paths resolve against the tour folder; anything else (javascript:) is dropped. */
function safeUrl(url, base) {
  if (!url || typeof url !== 'string') return null;
  try {
    const u = new URL(url, base);
    return u.protocol === 'https:' || u.protocol === 'http:' ? u.href : null;
  } catch {
    return null;
  }
}

/** A tag's media: YouTube and Vimeo links become players, video and image files play or show inline. */
function mediaElement(url, base) {
  const href = safeUrl(url, base);
  if (!href) return null;
  const u = new URL(href);
  const host = u.hostname.replace(/^(www|m)\./, '');
  const id = (value) => (value && /^[\w-]{5,32}$/.test(value) ? value : null);
  let embed = null;
  if (host === 'youtube.com') {
    const v = id(u.searchParams.get('v') || u.pathname.match(/^\/(?:embed|shorts)\/([^/?#]+)/)?.[1]);
    if (v) embed = `https://www.youtube-nocookie.com/embed/${v}`;
  } else if (host === 'youtu.be') {
    const v = id(u.pathname.slice(1).split('/')[0]);
    if (v) embed = `https://www.youtube-nocookie.com/embed/${v}`;
  } else if (host === 'vimeo.com' || host === 'player.vimeo.com') {
    const v = u.pathname.match(/(\d{5,12})/)?.[1];
    if (v) embed = `https://player.vimeo.com/video/${v}`;
  }
  if (embed) {
    const frame = document.createElement('iframe');
    frame.src = embed;
    frame.allow = 'autoplay; fullscreen; picture-in-picture; encrypted-media';
    frame.allowFullscreen = true;
    frame.referrerPolicy = 'strict-origin-when-cross-origin';
    frame.setAttribute('sandbox', 'allow-scripts allow-same-origin allow-presentation allow-popups');
    return frame;
  }
  if (/\.(mp4|webm|m4v|mov)$/i.test(u.pathname)) {
    const video = document.createElement('video');
    video.src = href;
    video.controls = true;
    video.playsInline = true;
    video.preload = 'metadata';
    return video;
  }
  if (/\.(jpe?g|png|webp|avif|gif)$/i.test(u.pathname)) {
    const img = document.createElement('img');
    img.src = href;
    img.alt = '';
    img.decoding = 'async';
    return img;
  }
  return null;
}

/**
 * The point a tour.json "start" names: its point id when this style has it, else the point nearest its position (point
 * names differ between styles; the spot doesn't). Without a z the nearest is by plan position, lowest floor first.
 */
function startPoint(tour, start) {
  if (!start || typeof start !== 'object') return null;
  const points = tour.points || [];
  const named = typeof start.point === 'string' && points.find((p) => p.id === start.point);
  if (named) return named;
  const at = start.position;
  if (!at || !Number.isFinite(Number(at.x)) || !Number.isFinite(Number(at.y))) return null;
  const hasZ = Number.isFinite(Number(at.z));
  const cost = (p) => Math.hypot(p.position.x - at.x, p.position.y - at.y)
    + (hasZ ? Math.abs(p.position.z - at.z) : (p.floor ?? 0) * 1e6);
  return points.reduce((best, p) => (!best || cost(p) < cost(best) ? p : best), null);
}

/** Metres, then feet and inches: "2.43 m · 7′ 11″". */
function formatLength(meters) {
  const inches = Math.round(meters / 0.0254);
  return `${meters.toFixed(2)} m · ${Math.floor(inches / 12)}′ ${inches % 12}″`;
}

function toggleFullscreen() {
  if (document.fullscreenElement || document.webkitFullscreenElement) {
    (document.exitFullscreen || document.webkitExitFullscreen)?.call(document);
  } else {
    (document.documentElement.requestFullscreen || document.documentElement.webkitRequestFullscreen)?.call(document.documentElement);
  }
}

function showMessage(html) {
  $('message').innerHTML = html;
  $('message').hidden = false;
}

async function main() {
  if (location.protocol === 'file:') {
    showMessage('Browsers block panoramas opened straight from disk.<br>Use <b>Open Viewer</b> on the Pano 360 Camera in Unreal, or serve this folder with any web server.');
    return;
  }

  let baseUrl = new URL('./', location.href);
  let tour;
  let styles = null;
  let start = null; // tour.json "start": where the tour opens when the link names no point
  try {
    const response = await fetch(new URL('tour.json', baseUrl), { cache: 'no-cache' });
    tour = await response.json();
    start = tour.start ?? null;
    // A tour captured in several styles: this tour.json lists them, each style is a whole tour in its own folder.
    const list = (Array.isArray(tour.styles) ? tour.styles : [])
      .filter((s) => s && typeof s.id === 'string' && typeof s.path === 'string')
      .map((s) => ({ id: s.id, name: s.name || s.id, color: s.color, url: new URL(`${s.path.replace(/\/?$/, '/')}tour.json`, baseUrl).href }))
      .filter((s) => new URL(s.url).origin === location.origin);
    if (list.length) {
      const wanted = new URLSearchParams(location.search).get('style');
      const style = list.find((s) => s.id === wanted) || list[0];
      const index = tour;
      const styleResponse = await fetch(style.url, { cache: 'no-cache' });
      if (!styleResponse.ok) throw new Error(`${style.url}: HTTP ${styleResponse.status}`);
      tour = await styleResponse.json();
      start = tour.start ?? start;
      style.tour = tour; // the viewer keeps it, so switching back to this style needs no request
      if (index.name) tour.name = index.name;
      if (index.subtitle) tour.subtitle = index.subtitle;
      baseUrl = new URL('./', style.url);
      styles = { list, current: style.id };
    }
  } catch (error) {
    showMessage('Could not load tour.json from this folder.');
    console.error(error);
    return;
  }
  if (!tour.points?.length) {
    showMessage('This tour has no panoramas yet.');
    return;
  }

  // #<point id>, then optionally the view a shared link holds: &h=<yaw>&p=<pitch> in degrees and &z=<zoom>, and
  // &v=dollhouse or &v=plan to open there instead of the 360 (a page embedding the tour for its dollhouse). A
  // hand-edited or truncated link (#%E0) must not stop the tour from starting; it just opens at the first point.
  const [rawId = '', ...params] = location.hash.slice(1).split('&');
  let startId = '';
  try {
    startId = decodeURIComponent(rawId);
  } catch {
    console.warn('Ignoring malformed point id in the URL:', location.hash);
  }
  const startView = {};
  for (const param of params) {
    const [key, value] = param.split('=');
    if (['h', 'p', 'z'].includes(key) && value && Number.isFinite(Number(value))) startView[key] = Number(value);
    if (key === 'v' && (value === 'dollhouse' || value === 'plan')) startView.v = value;
  }
  // Or in the page's query, like ?style= (an embedding page that keeps the hash to the point: older viewers read
  // the whole hash as the point id).
  const queryView = new URLSearchParams(location.search).get('v');
  if (!startView.v && (queryView === 'dollhouse' || queryView === 'plan')) startView.v = queryView;
  // It only says how to open: off the address now, so a reload or a link shared later opens where you are.
  if (queryView !== null) {
    const url = new URL(location.href);
    url.searchParams.delete('v');
    history.replaceState(history.state, '', url);
  }
  // No point in the link: the tour's own start (its front door, say), facing the way it says.
  const opening = startId ? null : startPoint(tour, start);
  if (opening) {
    startId = opening.id;
    // Unreal yaw turns clockwise seen from above; the view's yaw the other way.
    if (startView.h == null && Number.isFinite(Number(start.heading))) startView.h = -Number(start.heading);
  }

  let viewer;
  try {
    viewer = new TourViewer(tour, baseUrl, styles);
  } catch (error) {
    showMessage('This browser could not start WebGL 2 for the 3D viewer.<br>Try reloading the page or closing other tabs.');
    console.error(error);
    return;
  }
  for (const style of styles?.list || []) {
    if (style.tour) viewer.styleTours.set(style.id, Promise.resolve(style.tour));
  }
  window.tourViewer = viewer;
  await viewer.start(startId, startView);
  // The dollhouse needs depth; a tour without it opens its 2D plan for either. setMode ignores a call while the
  // opening view still fades in, so wait for it to settle first (a few seconds at most).
  if (startView.v) {
    for (let i = 0; i < 300 && (viewer.transition || viewer.fly); i++) await new Promise(requestAnimationFrame);
    await viewer.setMode(startView.v === 'dollhouse' && !viewer.hasDepth ? 'plan' : startView.v);
  }
}

main();
