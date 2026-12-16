/**
 * Section 5: Real-Time Interactive 3D GNM Head Demo (WebGL / Three.js)
 *
 * Self-contained, offline-compatible (file://) modular widget exposing
 * `window.GNMSec5Demo`. Requires Three.js (r134 UMD), THREE.OrbitControls,
 * and `window.GNM_DATA` (from assets/model/gnm_data.js).
 */
(function (root) {
  'use strict';

  // ---------------------------------------------------------------------------
  // Base64 & Nested Array -> TypedArray decoding (browser & Node compatible)
  // ---------------------------------------------------------------------------
  function decodeBase64Bytes(b64) {
    if (typeof atob === 'function') {
      const bin = atob(b64);
      const len = bin.length;
      const bytes = new Uint8Array(len);
      for (let i = 0; i < len; i++) {
        bytes[i] = bin.charCodeAt(i);
      }
      return bytes;
    }
    if (typeof Buffer !== 'undefined') {
      const buf = Buffer.from(b64, 'base64');
      return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
    }
    throw new Error('No base64 decoder available');
  }

  function flattenNumbers(arr, out) {
    for (let i = 0; i < arr.length; i++) {
      const el = arr[i];
      if (Array.isArray(el)) {
        flattenNumbers(el, out);
      } else {
        out.push(el);
      }
    }
    return out;
  }

  function decodeTypedArray(src, TypedCtor) {
    if (src == null) return null;
    if (src instanceof TypedCtor) return src;
    if (typeof src === 'string') {
      const bytes = decodeBase64Bytes(src);
      const aligned = new ArrayBuffer(bytes.byteLength);
      new Uint8Array(aligned).set(bytes);
      return new TypedCtor(aligned);
    }
    if (ArrayBuffer.isView(src)) {
      return new TypedCtor(src);
    }
    if (Array.isArray(src)) {
      if (src.length > 0 && Array.isArray(src[0])) {
        return new TypedCtor(flattenNumbers(src, []));
      }
      return new TypedCtor(src);
    }
    if (typeof src === 'object' && typeof src.data === 'string') {
      return decodeTypedArray(src.data, TypedCtor);
    }
    throw new Error('Unsupported typed array source');
  }

  // ---------------------------------------------------------------------------
  // Pure JS GNM Forward-Pass Solver (Zero per-frame allocations)
  // ---------------------------------------------------------------------------
  const DEG2RAD = Math.PI / 180.0;

  /**
   * Converts intrinsic YXZ Euler angles (yaw about +Y, pitch about +X, roll about +Z)
   * in radians to a GNM Rodrigues axis-angle vector written into out[offset..offset+2].
   * Matches gnm_common.rotation_matrix_to_axis_angles convention (angle in [0, pi]).
   */
  function eulerYXZToAxisAngle(pitch, yaw, roll, out, offset) {
    const nz = (pitch !== 0 ? 1 : 0) + (yaw !== 0 ? 1 : 0) + (roll !== 0 ? 1 : 0);
    if (nz === 0) {
      out[offset] = 0;
      out[offset + 1] = 0;
      out[offset + 2] = 0;
      return;
    }
    if (nz === 1) {
      out[offset] = pitch;
      out[offset + 1] = yaw;
      out[offset + 2] = roll;
      return;
    }

    // Quaternion composition q = q_y(yaw) * q_x(pitch) * q_z(roll)
    const hx = pitch * 0.5;
    const hy = yaw * 0.5;
    const hz = roll * 0.5;
    const cx = Math.cos(hx), sx = Math.sin(hx);
    const cy = Math.cos(hy), sy = Math.sin(hy);
    const cz = Math.cos(hz), sz = Math.sin(hz);

    let qw = cy * cx * cz + sy * sx * sz;
    let qx = cy * sx * cz + sy * cx * sz;
    let qy = sy * cx * cz - cy * sx * sz;
    let qz = cy * cx * sz - sy * sx * cz;

    if (qw < 0) {
      qw = -qw; qx = -qx; qy = -qy; qz = -qz;
    }
    const sinHalf = Math.sqrt(qx * qx + qy * qy + qz * qz);
    if (sinHalf < 1e-8) {
      out[offset] = 0;
      out[offset + 1] = 0;
      out[offset + 2] = 0;
      return;
    }
    const factor = (2.0 * Math.atan2(sinHalf, qw)) / sinHalf;
    out[offset] = qx * factor;
    out[offset + 1] = qy * factor;
    out[offset + 2] = qz * factor;
  }

  /**
   * Builds a sparse per-component representation (vertex indices + float32 xyz deltas)
   * from a quantized Int16Array (or dense Float32Array) basis of shape [K, V, 3].
   * Exact bit-identical match to dense evaluation while skipping zero displacements.
   */
  function buildSparseBasis(rawBasis, scales, numComponents, numVertices) {
    const isInt16 = rawBasis instanceof Int16Array;
    const components = new Array(numComponents);
    const stride = numVertices * 3;

    for (let k = 0; k < numComponents; k++) {
      const s = scales ? scales[k] : 1.0;
      const base = k * stride;
      let count = 0;
      if (isInt16) {
        for (let v = 0; v < numVertices; v++) {
          const i3 = base + v * 3;
          if (rawBasis[i3] !== 0 || rawBasis[i3 + 1] !== 0 || rawBasis[i3 + 2] !== 0) {
            count++;
          }
        }
      } else {
        for (let v = 0; v < numVertices; v++) {
          const i3 = base + v * 3;
          if (
            Math.abs(rawBasis[i3]) > 1e-9 ||
            Math.abs(rawBasis[i3 + 1]) > 1e-9 ||
            Math.abs(rawBasis[i3 + 2]) > 1e-9
          ) {
            count++;
          }
        }
      }

      const indices = new Uint16Array(count);
      const deltas = new Float32Array(count * 3);
      let dst = 0;
      if (isInt16) {
        for (let v = 0; v < numVertices; v++) {
          const i3 = base + v * 3;
          const x = rawBasis[i3];
          const y = rawBasis[i3 + 1];
          const z = rawBasis[i3 + 2];
          if (x !== 0 || y !== 0 || z !== 0) {
            indices[dst] = v;
            const d3 = dst * 3;
            deltas[d3] = x * s;
            deltas[d3 + 1] = y * s;
            deltas[d3 + 2] = z * s;
            dst++;
          }
        }
      } else {
        for (let v = 0; v < numVertices; v++) {
          const i3 = base + v * 3;
          const x = rawBasis[i3];
          const y = rawBasis[i3 + 1];
          const z = rawBasis[i3 + 2];
          if (Math.abs(x) > 1e-9 || Math.abs(y) > 1e-9 || Math.abs(z) > 1e-9) {
            indices[dst] = v;
            const d3 = dst * 3;
            deltas[d3] = x * s;
            deltas[d3 + 1] = y * s;
            deltas[d3 + 2] = z * s;
            dst++;
          }
        }
      }
      components[k] = { count: count, indices: indices, deltas: deltas };
    }
    return components;
  }

  /**
   * Unpacks `window.GNM_DATA` into normalized typed arrays.
   */
  function unpackModelData(raw) {
    if (!raw) throw new Error('GNM_DATA is not loaded');

    const templateVertices = decodeTypedArray(raw.templateVertices, Float32Array);
    const numVertices = raw.numVertices || (templateVertices.length / 3);
    const numUvVertices = raw.numUvVertices || numVertices;

    const triangles = decodeTypedArray(raw.triangles, Uint16Array);
    const uvTriangles = raw.uvTriangles ? decodeTypedArray(raw.uvTriangles, Uint16Array) : triangles;
    const uvVertexRemap = raw.uvVertexRemap ? decodeTypedArray(raw.uvVertexRemap, Uint16Array) : null;
    const uvCoords = raw.uvCoords ? decodeTypedArray(raw.uvCoords, Float32Array) : null;
    const vertexColorsU8 = raw.vertexColors ? decodeTypedArray(raw.vertexColors, Uint8Array) : null;

    const templateJointPositions = decodeTypedArray(raw.templateJointPositions, Float32Array);
    const numJoints = raw.numJoints || (templateJointPositions.length / 3);
    const jointParentIndices = Int32Array.from(raw.jointParentIndices || [-1, 0, 1, 1]);
    const jointNames = raw.jointNames || ['neck', 'head', 'left_eye', 'right_eye'];

    const skinningWeights = decodeTypedArray(raw.skinningWeights, Float32Array);

    const idObj = raw.identityBasis;
    const idIsF32 = idObj && idObj.dtype === 'float32';
    const identityBasisRaw = decodeTypedArray(idObj.data || idObj, idIsF32 ? Float32Array : Int16Array);
    const identityScales = idObj.scales ? Float32Array.from(idObj.scales) : null;
    const numIdentity = raw.numIdentity || (identityScales ? identityScales.length : 10);

    const jointIdentityBasis = decodeTypedArray(raw.jointIdentityBasis, Float32Array);

    const exObj = raw.expressionBasis;
    const exIsF32 = exObj && exObj.dtype === 'float32';
    const expressionBasisRaw = decodeTypedArray(exObj.data || exObj, exIsF32 ? Float32Array : Int16Array);
    const expressionScales = exObj.scales ? Float32Array.from(exObj.scales) : null;
    const numExpression = raw.numExpression || (expressionScales ? expressionScales.length : 21);

    const partTriangles = {};
    if (raw.partTriangles) {
      Object.keys(raw.partTriangles).forEach((k) => {
        partTriangles[k] = decodeTypedArray(raw.partTriangles[k], Uint16Array);
      });
    }

    return {
      raw: raw,
      numVertices: numVertices,
      numUvVertices: numUvVertices,
      numJoints: numJoints,
      numIdentity: numIdentity,
      numExpression: numExpression,
      templateVertices: templateVertices,
      triangles: triangles,
      uvTriangles: uvTriangles,
      uvVertexRemap: uvVertexRemap,
      uvCoords: uvCoords,
      vertexColorsU8: vertexColorsU8,
      templateJointPositions: templateJointPositions,
      jointParentIndices: jointParentIndices,
      jointNames: jointNames,
      skinningWeights: skinningWeights,
      identityBasisRaw: identityBasisRaw,
      identityScales: identityScales,
      jointIdentityBasis: jointIdentityBasis,
      expressionBasisRaw: expressionBasisRaw,
      expressionScales: expressionScales,
      partTriangles: partTriangles,
    };
  }

  class GNMSolver {
    constructor(modelData) {
      const data = modelData.templateVertices instanceof Float32Array
        ? modelData
        : unpackModelData(modelData);

      this.numVertices = data.numVertices;
      this.numJoints = data.numJoints;
      this.numIdentity = data.numIdentity;
      this.numExpression = data.numExpression;

      this.templateVertices = data.templateVertices;
      this.templateJointPositions = data.templateJointPositions;
      this.jointParentIndices = data.jointParentIndices;
      this.jointIdentityBasis = data.jointIdentityBasis;
      this.triangles = data.triangles;

      // Build visible triangle index flat array for fast normal computation
      if (data.partTriangles && data.partTriangles.visible && data.triangles) {
        const visIds = data.partTriangles.visible;
        const visTris = new Uint16Array(visIds.length * 3);
        const allTris = data.triangles;
        for (let i = 0; i < visIds.length; i++) {
          const t3 = visIds[i] * 3;
          const d3 = i * 3;
          visTris[d3] = allTris[t3];
          visTris[d3 + 1] = allTris[t3 + 1];
          visTris[d3 + 2] = allTris[t3 + 2];
        }
        this.normalTriangles = visTris;
      } else {
        this.normalTriangles = data.triangles;
      }

      // Sparse basis for high-FPS blendshape evaluation (exact bit match)
      this.identitySparse = buildSparseBasis(
        data.identityBasisRaw,
        data.identityScales,
        this.numIdentity,
        this.numVertices
      );
      this.expressionSparse = buildSparseBasis(
        data.expressionBasisRaw,
        data.expressionScales,
        this.numExpression,
        this.numVertices
      );

      // Interleave skinning weights (J, V) -> (V, J) for cache-friendly LBS
      const V = this.numVertices;
      const J = this.numJoints;
      const sw = data.skinningWeights;
      this.skinningWeightsInterleaved = new Float32Array(V * J);
      for (let v = 0; v < V; v++) {
        const base = v * J;
        for (let j = 0; j < J; j++) {
          this.skinningWeightsInterleaved[base + j] = sw[j * V + v];
        }
      }

      // Pre-allocated scratch buffers (zero allocations per frame)
      this.bindVerts = new Float32Array(V * 3);
      this.posedVerts = new Float32Array(V * 3);
      this.vertexNormals = new Float32Array(V * 3);
      this.bindJoints = new Float32Array(J * 3);
      this.localR = new Float32Array(J * 9);
      this.worldR = new Float32Array(J * 9);
      this.worldT = new Float32Array(J * 3);
      this.skinT = new Float32Array(J * 3);
    }

    /**
     * Exact GNM forward pass:
     *   V_B = T + sum(beta_i * I_i) + sum(phi_j * E_j)
     *   J_B = J + sum(beta_i * Q_i)
     *   X_k = FK(J_B, Rodrigues(rotations), translation)
     *   V_W = LBS(V_B, J_B, X_k, skinning_weights)
     */
    evaluate(identity, expression, rotations, translation) {
      const V = this.numVertices;
      const J = this.numJoints;
      const bindVerts = this.bindVerts;
      const posedVerts = this.posedVerts;
      const bindJoints = this.bindJoints;

      // 1. V_B = T + sum(beta_i * I_i) + sum(phi_j * E_j)
      bindVerts.set(this.templateVertices);

      if (identity) {
        const idLen = Math.min(identity.length, this.numIdentity);
        for (let k = 0; k < idLen; k++) {
          const w = identity[k];
          if (w === 0) continue;
          const comp = this.identitySparse[k];
          const idx = comp.indices;
          const del = comp.deltas;
          const cnt = comp.count;
          for (let i = 0; i < cnt; i++) {
            const vIdx3 = idx[i] * 3;
            const d3 = i * 3;
            bindVerts[vIdx3] += w * del[d3];
            bindVerts[vIdx3 + 1] += w * del[d3 + 1];
            bindVerts[vIdx3 + 2] += w * del[d3 + 2];
          }
        }
      }

      if (expression) {
        const exLen = Math.min(expression.length, this.numExpression);
        for (let k = 0; k < exLen; k++) {
          const w = expression[k];
          if (w === 0) continue;
          const comp = this.expressionSparse[k];
          const idx = comp.indices;
          const del = comp.deltas;
          const cnt = comp.count;
          for (let i = 0; i < cnt; i++) {
            const vIdx3 = idx[i] * 3;
            const d3 = i * 3;
            bindVerts[vIdx3] += w * del[d3];
            bindVerts[vIdx3 + 1] += w * del[d3 + 1];
            bindVerts[vIdx3 + 2] += w * del[d3 + 2];
          }
        }
      }

      // 2. J_B = J + sum(beta_i * Q_i)
      bindJoints.set(this.templateJointPositions);
      if (identity && this.jointIdentityBasis) {
        const idLen = Math.min(identity.length, this.numIdentity);
        const qBasis = this.jointIdentityBasis;
        const jStride = J * 3;
        for (let k = 0; k < idLen; k++) {
          const w = identity[k];
          if (w === 0) continue;
          const base = k * jStride;
          for (let m = 0; m < jStride; m++) {
            bindJoints[m] += w * qBasis[base + m];
          }
        }
      }

      // Fast path when pose is strictly identity
      let hasPose = false;
      if (rotations) {
        for (let i = 0; i < J * 3; i++) {
          if (rotations[i] !== 0) { hasPose = true; break; }
        }
      }
      const tx = translation ? translation[0] : 0;
      const ty = translation ? translation[1] : 0;
      const tz = translation ? translation[2] : 0;
      if (!hasPose && tx === 0 && ty === 0 && tz === 0) {
        posedVerts.set(bindVerts);
        return posedVerts;
      }

      // 3. Rodrigues axis-angle -> 3x3 local rotation matrices
      const localR = this.localR;
      for (let j = 0; j < J; j++) {
        const rOff = j * 9;
        const ax = rotations ? rotations[j * 3] : 0;
        const ay = rotations ? rotations[j * 3 + 1] : 0;
        const az = rotations ? rotations[j * 3 + 2] : 0;
        const normSq = ax * ax + ay * ay + az * az;
        if (normSq < 1e-12) {
          localR[rOff] = 1; localR[rOff + 1] = 0; localR[rOff + 2] = 0;
          localR[rOff + 3] = 0; localR[rOff + 4] = 1; localR[rOff + 5] = 0;
          localR[rOff + 6] = 0; localR[rOff + 7] = 0; localR[rOff + 8] = 1;
        } else {
          const angle = Math.sqrt(normSq);
          const invA = 1.0 / angle;
          const ux = ax * invA;
          const uy = ay * invA;
          const uz = az * invA;
          const s = Math.sin(angle);
          const c = Math.cos(angle);
          const omc = 1.0 - c;

          localR[rOff] = c + ux * ux * omc;
          localR[rOff + 1] = ux * uy * omc - uz * s;
          localR[rOff + 2] = ux * uz * omc + uy * s;
          localR[rOff + 3] = uy * ux * omc + uz * s;
          localR[rOff + 4] = c + uy * uy * omc;
          localR[rOff + 5] = uy * uz * omc - ux * s;
          localR[rOff + 6] = uz * ux * omc - uy * s;
          localR[rOff + 7] = uz * uy * omc + ux * s;
          localR[rOff + 8] = c + uz * uz * omc;
        }
      }

      // 4. Forward kinematics along parent chain [-1, 0, 1, 1]
      const worldR = this.worldR;
      const worldT = this.worldT;
      const skinT = this.skinT;
      const parents = this.jointParentIndices;

      for (let m = 0; m < 9; m++) worldR[m] = localR[m];
      worldT[0] = bindJoints[0] + tx;
      worldT[1] = bindJoints[1] + ty;
      worldT[2] = bindJoints[2] + tz;

      for (let j = 1; j < J; j++) {
        const p = parents[j];
        const pR = p * 9;
        const jR = j * 9;
        const pT = p * 3;
        const jT = j * 3;

        const a00 = worldR[pR], a01 = worldR[pR + 1], a02 = worldR[pR + 2];
        const a10 = worldR[pR + 3], a11 = worldR[pR + 4], a12 = worldR[pR + 5];
        const a20 = worldR[pR + 6], a21 = worldR[pR + 7], a22 = worldR[pR + 8];

        const b00 = localR[jR], b01 = localR[jR + 1], b02 = localR[jR + 2];
        const b10 = localR[jR + 3], b11 = localR[jR + 4], b12 = localR[jR + 5];
        const b20 = localR[jR + 6], b21 = localR[jR + 7], b22 = localR[jR + 8];

        worldR[jR] = a00 * b00 + a01 * b10 + a02 * b20;
        worldR[jR + 1] = a00 * b01 + a01 * b11 + a02 * b21;
        worldR[jR + 2] = a00 * b02 + a01 * b12 + a02 * b22;
        worldR[jR + 3] = a10 * b00 + a11 * b10 + a12 * b20;
        worldR[jR + 4] = a10 * b01 + a11 * b11 + a12 * b21;
        worldR[jR + 5] = a10 * b02 + a11 * b12 + a12 * b22;
        worldR[jR + 6] = a20 * b00 + a21 * b10 + a22 * b20;
        worldR[jR + 7] = a20 * b01 + a21 * b11 + a22 * b21;
        worldR[jR + 8] = a20 * b02 + a21 * b12 + a22 * b22;

        const dx = bindJoints[jT] - bindJoints[pT];
        const dy = bindJoints[jT + 1] - bindJoints[pT + 1];
        const dz = bindJoints[jT + 2] - bindJoints[pT + 2];

        worldT[jT] = worldT[pT] + a00 * dx + a01 * dy + a02 * dz;
        worldT[jT + 1] = worldT[pT + 1] + a10 * dx + a11 * dy + a12 * dz;
        worldT[jT + 2] = worldT[pT + 2] + a20 * dx + a21 * dy + a22 * dz;
      }

      // Bind-to-world translation: skinT[j] = worldT[j] - worldR[j] * J_B[j]
      for (let j = 0; j < J; j++) {
        const r = j * 9;
        const t = j * 3;
        const jx = bindJoints[t], jy = bindJoints[t + 1], jz = bindJoints[t + 2];
        skinT[t] = worldT[t] - (worldR[r] * jx + worldR[r + 1] * jy + worldR[r + 2] * jz);
        skinT[t + 1] = worldT[t + 1] - (worldR[r + 3] * jx + worldR[r + 4] * jy + worldR[r + 5] * jz);
        skinT[t + 2] = worldT[t + 2] - (worldR[r + 6] * jx + worldR[r + 7] * jy + worldR[r + 8] * jz);
      }

      // 5. Linear Blend Skinning (fast unrolled loop for J === 4)
      const weights = this.skinningWeightsInterleaved;
      if (J === 4) {
        const r0_00 = worldR[0], r0_01 = worldR[1], r0_02 = worldR[2],
          r0_10 = worldR[3], r0_11 = worldR[4], r0_12 = worldR[5],
          r0_20 = worldR[6], r0_21 = worldR[7], r0_22 = worldR[8],
          t0_0 = skinT[0], t0_1 = skinT[1], t0_2 = skinT[2];
        const r1_00 = worldR[9], r1_01 = worldR[10], r1_02 = worldR[11],
          r1_10 = worldR[12], r1_11 = worldR[13], r1_12 = worldR[14],
          r1_20 = worldR[15], r1_21 = worldR[16], r1_22 = worldR[17],
          t1_0 = skinT[3], t1_1 = skinT[4], t1_2 = skinT[5];
        const r2_00 = worldR[18], r2_01 = worldR[19], r2_02 = worldR[20],
          r2_10 = worldR[21], r2_11 = worldR[22], r2_12 = worldR[23],
          r2_20 = worldR[24], r2_21 = worldR[25], r2_22 = worldR[26],
          t2_0 = skinT[6], t2_1 = skinT[7], t2_2 = skinT[8];
        const r3_00 = worldR[27], r3_01 = worldR[28], r3_02 = worldR[29],
          r3_10 = worldR[30], r3_11 = worldR[31], r3_12 = worldR[32],
          r3_20 = worldR[33], r3_21 = worldR[34], r3_22 = worldR[35],
          t3_0 = skinT[9], t3_1 = skinT[10], t3_2 = skinT[11];

        for (let v = 0, vIdx3 = 0, v4 = 0; v < V; v++, vIdx3 += 3, v4 += 4) {
          const vx = bindVerts[vIdx3];
          const vy = bindVerts[vIdx3 + 1];
          const vz = bindVerts[vIdx3 + 2];

          const w0 = weights[v4];
          const w1 = weights[v4 + 1];
          const w2 = weights[v4 + 2];
          const w3 = weights[v4 + 3];

          let ox = 0, oy = 0, oz = 0;
          if (w0 !== 0) {
            ox += w0 * (r0_00 * vx + r0_01 * vy + r0_02 * vz + t0_0);
            oy += w0 * (r0_10 * vx + r0_11 * vy + r0_12 * vz + t0_1);
            oz += w0 * (r0_20 * vx + r0_21 * vy + r0_22 * vz + t0_2);
          }
          if (w1 !== 0) {
            ox += w1 * (r1_00 * vx + r1_01 * vy + r1_02 * vz + t1_0);
            oy += w1 * (r1_10 * vx + r1_11 * vy + r1_12 * vz + t1_1);
            oz += w1 * (r1_20 * vx + r1_21 * vy + r1_22 * vz + t1_2);
          }
          if (w2 !== 0) {
            ox += w2 * (r2_00 * vx + r2_01 * vy + r2_02 * vz + t2_0);
            oy += w2 * (r2_10 * vx + r2_11 * vy + r2_12 * vz + t2_1);
            oz += w2 * (r2_20 * vx + r2_21 * vy + r2_22 * vz + t2_2);
          }
          if (w3 !== 0) {
            ox += w3 * (r3_00 * vx + r3_01 * vy + r3_02 * vz + t3_0);
            oy += w3 * (r3_10 * vx + r3_11 * vy + r3_12 * vz + t3_1);
            oz += w3 * (r3_20 * vx + r3_21 * vy + r3_22 * vz + t3_2);
          }

          posedVerts[vIdx3] = ox;
          posedVerts[vIdx3 + 1] = oy;
          posedVerts[vIdx3 + 2] = oz;
        }
      } else {
        for (let v = 0; v < V; v++) {
          const vIdx3 = v * 3;
          const vJ = v * J;
          const vx = bindVerts[vIdx3], vy = bindVerts[vIdx3 + 1], vz = bindVerts[vIdx3 + 2];
          let ox = 0, oy = 0, oz = 0;
          for (let j = 0; j < J; j++) {
            const w = weights[vJ + j];
            if (w === 0) continue;
            const r = j * 9;
            const t = j * 3;
            ox += w * (worldR[r] * vx + worldR[r + 1] * vy + worldR[r + 2] * vz + skinT[t]);
            oy += w * (worldR[r + 3] * vx + worldR[r + 4] * vy + worldR[r + 5] * vz + skinT[t + 1]);
            oz += w * (worldR[r + 6] * vx + worldR[r + 7] * vy + worldR[r + 8] * vz + skinT[t + 2]);
          }
          posedVerts[vIdx3] = ox;
          posedVerts[vIdx3 + 1] = oy;
          posedVerts[vIdx3 + 2] = oz;
        }
      }

      return posedVerts;
    }

    /**
     * Zero-allocation area-weighted smooth vertex normals on the welded
     * 17,821-vertex topology (area-weighted smooth vertex normals).
     */
    computeVertexNormals(trianglesOverride) {
      const tris = trianglesOverride || this.normalTriangles;
      const verts = this.posedVerts;
      const norms = this.vertexNormals;
      norms.fill(0);

      const nIdx = tris.length;
      for (let i = 0; i < nIdx; i += 3) {
        const i0 = tris[i] * 3;
        const i1 = tris[i + 1] * 3;
        const i2 = tris[i + 2] * 3;

        const v0x = verts[i0], v0y = verts[i0 + 1], v0z = verts[i0 + 2];
        const e1x = verts[i1] - v0x, e1y = verts[i1 + 1] - v0y, e1z = verts[i1 + 2] - v0z;
        const e2x = verts[i2] - v0x, e2y = verts[i2 + 1] - v0y, e2z = verts[i2 + 2] - v0z;

        const nx = e1y * e2z - e1z * e2y;
        const ny = e1z * e2x - e1x * e2z;
        const nz = e1x * e2y - e1y * e2x;

        norms[i0] += nx; norms[i0 + 1] += ny; norms[i0 + 2] += nz;
        norms[i1] += nx; norms[i1 + 1] += ny; norms[i1 + 2] += nz;
        norms[i2] += nx; norms[i2 + 1] += ny; norms[i2 + 2] += nz;
      }

      const numCoords = this.numVertices * 3;
      for (let i = 0; i < numCoords; i += 3) {
        const nx = norms[i], ny = norms[i + 1], nz = norms[i + 2];
        const len = Math.sqrt(nx * nx + ny * ny + nz * nz);
        if (len > 1e-8) {
          const inv = 1.0 / len;
          norms[i] = nx * inv;
          norms[i + 1] = ny * inv;
          norms[i + 2] = nz * inv;
        }
      }
      return norms;
    }
  }

  // ---------------------------------------------------------------------------
  // Parameter Schema & Presets
  // ---------------------------------------------------------------------------
  const IDENTITY_GROUPS = [
    {
      id: 'id-head',
      title: 'Skin / Head',
      badge: '5 PCs',
      items: [
        { index: 0, key: 'head_000', label: 'Head PC 1', min: -3, max: 3, step: 0.05, def: 0 },
        { index: 1, key: 'head_001', label: 'Head PC 2', min: -3, max: 3, step: 0.05, def: 0 },
        { index: 2, key: 'head_002', label: 'Head PC 3', min: -3, max: 3, step: 0.05, def: 0 },
        { index: 3, key: 'head_003', label: 'Head PC 4', min: -3, max: 3, step: 0.05, def: 0 },
        { index: 4, key: 'head_004', label: 'Head PC 5', min: -3, max: 3, step: 0.05, def: 0 },
      ],
    },
    {
      id: 'id-teeth',
      title: 'Teeth',
      badge: '3 PCs',
      items: [
        { index: 5, key: 'teeth_000', label: 'Teeth PC 1', min: -3, max: 3, step: 0.05, def: 0 },
        { index: 6, key: 'teeth_001', label: 'Teeth PC 2', min: -3, max: 3, step: 0.05, def: 0 },
        { index: 7, key: 'teeth_002', label: 'Teeth PC 3', min: -3, max: 3, step: 0.05, def: 0 },
      ],
    },
    {
      id: 'id-eyes',
      title: 'Eyeballs',
      badge: '2 PCs',
      items: [
        { index: 8, key: 'eyes_000', label: 'Eyeball PC 1', min: -3, max: 3, step: 0.05, def: 0 },
        { index: 9, key: 'eyes_001', label: 'Eyeball PC 2', min: -3, max: 3, step: 0.05, def: 0 },
      ],
    },
  ];

  const EXPRESSION_GROUPS = [
    {
      id: 'ex-left-eye',
      title: 'Left Eye Region',
      badge: '5 PCs',
      hasMirrorToggle: true,
      items: [
        { index: 0, key: 'left_eye_region_000', label: 'Left Eye PC 1', min: -3, max: 3, step: 0.05, def: 0, mirrorPartner: 5 },
        { index: 1, key: 'left_eye_region_001', label: 'Left Eye PC 2', min: -3, max: 3, step: 0.05, def: 0, mirrorPartner: 6 },
        { index: 2, key: 'left_eye_region_002', label: 'Left Eye PC 3', min: -3, max: 3, step: 0.05, def: 0, mirrorPartner: 7 },
        { index: 3, key: 'left_eye_region_003', label: 'Left Eye PC 4', min: -3, max: 3, step: 0.05, def: 0, mirrorPartner: 8 },
        { index: 4, key: 'left_eye_region_004', label: 'Left Eye PC 5', min: -3, max: 3, step: 0.05, def: 0, mirrorPartner: 9 },
      ],
    },
    {
      id: 'ex-right-eye',
      title: 'Right Eye Region',
      badge: '5 PCs',
      items: [
        { index: 5, key: 'right_eye_region_000', label: 'Right Eye PC 1', min: -3, max: 3, step: 0.05, def: 0, mirrorPartner: 0 },
        { index: 6, key: 'right_eye_region_001', label: 'Right Eye PC 2', min: -3, max: 3, step: 0.05, def: 0, mirrorPartner: 1 },
        { index: 7, key: 'right_eye_region_002', label: 'Right Eye PC 3', min: -3, max: 3, step: 0.05, def: 0, mirrorPartner: 2 },
        { index: 8, key: 'right_eye_region_003', label: 'Right Eye PC 4', min: -3, max: 3, step: 0.05, def: 0, mirrorPartner: 3 },
        { index: 9, key: 'right_eye_region_004', label: 'Right Eye PC 5', min: -3, max: 3, step: 0.05, def: 0, mirrorPartner: 4 },
      ],
    },
    {
      id: 'ex-lower-face',
      title: 'Lower Face Region',
      badge: '5 PCs',
      items: [
        { index: 10, key: 'lower_face_region_000', label: 'Lower Face PC 1', min: -3, max: 3, step: 0.05, def: 0 },
        { index: 11, key: 'lower_face_region_001', label: 'Lower Face PC 2', min: -3, max: 3, step: 0.05, def: 0 },
        { index: 12, key: 'lower_face_region_002', label: 'Lower Face PC 3', min: -3, max: 3, step: 0.05, def: 0 },
        { index: 13, key: 'lower_face_region_003', label: 'Lower Face PC 4', min: -3, max: 3, step: 0.05, def: 0 },
        { index: 14, key: 'lower_face_region_004', label: 'Lower Face PC 5', min: -3, max: 3, step: 0.05, def: 0 },
      ],
    },
    {
      id: 'ex-tongue',
      title: 'Tongue',
      badge: 'Mean + 4 PCs',
      items: [
        { index: 15, key: 'tongue_mean', label: 'Tongue Mean (Comp. 0)', min: -0.5, max: 1.5, step: 0.05, def: 0 },
        { index: 16, key: 'tongue_000', label: 'Tongue PC 1 (Protrude)', min: -3, max: 3, step: 0.05, def: 0 },
        { index: 17, key: 'tongue_001', label: 'Tongue PC 2', min: -3, max: 3, step: 0.05, def: 0 },
        { index: 18, key: 'tongue_002', label: 'Tongue PC 3', min: -3, max: 3, step: 0.05, def: 0 },
        { index: 19, key: 'tongue_003', label: 'Tongue PC 4', min: -3, max: 3, step: 0.05, def: 0 },
      ],
    },
    {
      id: 'ex-pupil',
      title: 'Eyeball (Pupil Dilation)',
      badge: '1 PC',
      items: [
        { index: 20, key: 'pupils_000', label: 'Pupil Dilation', min: -3, max: 3, step: 0.05, def: 0 },
      ],
    },
  ];

  // Pose sliders stored as degrees in state.poseDeg:
  // [neckP, neckY, neckR, headP, headY, headR, lEyeP, lEyeY, rEyeP, rEyeY]
  const POSE_GROUPS = [
    {
      id: 'pose-neck',
      title: 'Neck Joint',
      badge: '3 DoF',
      items: [
        { index: 0, key: 'neck_pitch', label: 'Pitch', min: -25, max: 25, step: 0.5, def: 0, unit: '°' },
        { index: 1, key: 'neck_yaw', label: 'Yaw', min: -35, max: 35, step: 0.5, def: 0, unit: '°' },
        { index: 2, key: 'neck_roll', label: 'Roll', min: -20, max: 20, step: 0.5, def: 0, unit: '°' },
      ],
    },
    {
      id: 'pose-head',
      title: 'Head Joint',
      badge: '3 DoF',
      items: [
        { index: 3, key: 'head_pitch', label: 'Pitch', min: -30, max: 30, step: 0.5, def: 0, unit: '°' },
        { index: 4, key: 'head_yaw', label: 'Yaw', min: -45, max: 45, step: 0.5, def: 0, unit: '°' },
        { index: 5, key: 'head_roll', label: 'Roll', min: -25, max: 25, step: 0.5, def: 0, unit: '°' },
      ],
    },
    {
      id: 'pose-eyes',
      title: 'Eye Gaze',
      badge: '2 × 2 DoF',
      hasCoupleToggle: true,
      items: [
        { index: 6, key: 'left_eye_pitch', label: 'Left Eye Pitch', min: -25, max: 25, step: 0.5, def: 0, unit: '°', couplePartner: 8 },
        { index: 7, key: 'left_eye_yaw', label: 'Left Eye Yaw', min: -35, max: 35, step: 0.5, def: 0, unit: '°', couplePartner: 9 },
        { index: 8, key: 'right_eye_pitch', label: 'Right Eye Pitch', min: -25, max: 25, step: 0.5, def: 0, unit: '°', couplePartner: 6 },
        { index: 9, key: 'right_eye_yaw', label: 'Right Eye Yaw', min: -35, max: 35, step: 0.5, def: 0, unit: '°', couplePartner: 7 },
      ],
    },
  ];

  // Lighting & wireframe palette (Academic Light)
  const SCENE_CFG = {
    hemiSky: 0xf8fbff,
    hemiGround: 0xcbd5e1,
    hemiIntensity: 0.72,
    keyIntensity: 1.05,
    fillIntensity: 0.48,
    rimIntensity: 0.52,
    wireColor: 0x0b2540,
    wireOpacity: 0.28,
  };

  // ---------------------------------------------------------------------------
  // Scoped CSS injection
  // ---------------------------------------------------------------------------
  const STYLE_ID = 'gnm-sec5-widget-styles';

  function injectStyles() {
    if (typeof document === 'undefined' || document.getElementById(STYLE_ID)) return;
    const style = document.createElement('style');
    style.id = STYLE_ID;
    style.textContent = `
.gnm-s5-root {
  --s5-bg: var(--bg-surface, #ffffff);
  --s5-bg-muted: var(--bg-subtle, #f4f6fa);
  --s5-bg-elev: var(--bg-elevated, #ffffff);
  --s5-border: var(--border-color, #dde3ec);
  --s5-border-strong: var(--border-strong, #c5d0df);
  --s5-text: var(--text-primary, #111827);
  --s5-text-muted: var(--text-secondary, #4b5563);
  --s5-text-faint: var(--text-muted, #6b7280);
  --s5-accent: var(--accent, #2478d0);
  --s5-accent-soft: var(--accent-soft, rgba(36, 120, 208, 0.11));
  --s5-accent-text: #ffffff;
  --s5-shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
  --s5-radius: 14px;
  --s5-viewport-bg: radial-gradient(circle at 50% 42%, #f6f9fe 0%, #e4ecf6 100%);
  --s5-hud-bg: rgba(255, 255, 255, 0.86);
  --s5-hud-border: rgba(15, 23, 42, 0.1);
  --s5-track: #d5dfec;
  --s5-font: var(--font-sans, "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif);
  --s5-mono: var(--font-mono, ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace);

  font-family: var(--s5-font);
  color: var(--s5-text);
  background: var(--s5-bg);
  border: 1px solid var(--s5-border);
  border-radius: var(--s5-radius);
  box-shadow: var(--s5-shadow);
  overflow: hidden;
  display: grid;
  grid-template-columns: minmax(0, 1.38fr) minmax(320px, 0.92fr);
  min-height: 640px;
}

@media (max-width: 960px) {
  .gnm-s5-root {
    grid-template-columns: 1fr;
    min-height: auto;
  }
  .gnm-s5-viewport-col {
    min-height: 480px;
  }
  .gnm-s5-panel-col {
    border-left: none !important;
    border-top: 1px solid var(--s5-border);
    max-height: 540px;
  }
}

.gnm-s5-viewport-col {
  position: relative;
  display: flex;
  flex-direction: column;
  background: var(--s5-viewport-bg);
  min-height: 640px;
  user-select: none;
}

.gnm-s5-canvas-wrap {
  position: relative;
  flex: 1 1 auto;
  width: 100%;
  min-height: 460px;
  cursor: grab;
  overflow: hidden;
}

.gnm-s5-canvas-wrap:active {
  cursor: grabbing;
}

.gnm-s5-canvas-wrap canvas {
  display: block;
  width: 100% !important;
  height: 100% !important;
  outline: none;
}

.gnm-s5-vbar-top {
  position: absolute;
  top: 12px;
  left: 12px;
  right: 12px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  pointer-events: none;
  z-index: 5;
}

.gnm-s5-vbar-group {
  display: inline-flex;
  align-items: center;
  gap: 2px;
  padding: 3px;
  background: var(--s5-hud-bg);
  border: 1px solid var(--s5-hud-border);
  border-radius: 9px;
  backdrop-filter: blur(10px);
  -webkit-backdrop-filter: blur(10px);
  pointer-events: auto;
}

.gnm-s5-vbar-icon {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 24px;
  height: 24px;
  color: var(--s5-text-faint);
  flex-shrink: 0;
  cursor: default;
}

.gnm-s5-vbar-icon svg {
  width: 15px;
  height: 15px;
  display: block;
}

.gnm-s5-pill {
  appearance: none;
  border: 1px solid transparent;
  background: transparent;
  color: var(--s5-text-muted);
  font-family: var(--s5-font);
  font-size: 11.5px;
  font-weight: 500;
  padding: 4px 8px;
  border-radius: 6px;
  cursor: pointer;
  transition: background 0.14s ease, color 0.14s ease, border-color 0.14s ease;
  white-space: nowrap;
}

.gnm-s5-pill:hover {
  color: var(--s5-text);
  background: var(--s5-accent-soft);
}

.gnm-s5-pill.is-active {
  background: var(--s5-accent);
  color: var(--s5-accent-text);
  font-weight: 600;
}

.gnm-s5-vbar-bottom-left {
  position: absolute;
  bottom: 12px;
  left: 12px;
  display: inline-flex;
  align-items: center;
  gap: 3px;
  padding: 4px;
  background: var(--s5-hud-bg);
  border: 1px solid var(--s5-hud-border);
  border-radius: 10px;
  box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
  backdrop-filter: blur(10px);
  -webkit-backdrop-filter: blur(10px);
  z-index: 5;
}

.gnm-s5-vbar-bottom-left .gnm-s5-pill {
  color: var(--s5-text);
}

.gnm-s5-vbar-bottom-left .gnm-s5-pill:hover {
  color: var(--s5-accent);
  background: var(--s5-accent-soft);
}

.gnm-s5-vbar-divider {
  width: 1px;
  height: 16px;
  background: var(--s5-border);
  margin: 0 1px;
}

.gnm-s5-panel-col {
  display: flex;
  flex-direction: column;
  background: var(--s5-bg);
  border-left: 1px solid var(--s5-border);
  max-height: 680px;
}

.gnm-s5-tabs {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 4px;
  padding: 10px 12px 8px;
  background: var(--s5-bg-muted);
  border-bottom: 1px solid var(--s5-border);
}

.gnm-s5-tab {
  appearance: none;
  border: 1px solid transparent;
  background: transparent;
  color: var(--s5-text-muted);
  font-family: var(--s5-font);
  font-size: 13px;
  font-weight: 600;
  padding: 8px 6px;
  border-radius: 8px;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  transition: background 0.14s ease, color 0.14s ease, border-color 0.14s ease;
}

.gnm-s5-tab:hover {
  color: var(--s5-text);
  background: var(--s5-accent-soft);
}

.gnm-s5-tab.is-active {
  background: var(--s5-bg-elev);
  color: var(--s5-accent);
  border-color: var(--s5-border);
  box-shadow: 0 2px 6px rgba(15, 23, 42, 0.06);
}

.gnm-s5-tab-count {
  font-size: 10.5px;
  font-family: var(--s5-mono);
  padding: 1px 5px;
  border-radius: 99px;
  background: var(--s5-accent-soft);
  color: var(--s5-accent);
}

.gnm-s5-panel-body {
  flex: 1 1 auto;
  overflow-y: auto;
  padding: 12px 14px 16px;
}

.gnm-s5-pane {
  display: none;
}

.gnm-s5-pane.is-active {
  display: block;
}

.gnm-s5-pane-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 10px;
}

.gnm-s5-pane-desc {
  font-size: 12px;
  color: var(--s5-text-faint);
  line-height: 1.35;
}

.gnm-s5-btn-sm {
  appearance: none;
  border: 1px solid var(--s5-border);
  background: var(--s5-bg-muted);
  color: var(--s5-text-muted);
  font-family: var(--s5-font);
  font-size: 11.5px;
  font-weight: 500;
  padding: 4px 9px;
  border-radius: 7px;
  cursor: pointer;
  white-space: nowrap;
  transition: border-color 0.14s ease, color 0.14s ease;
}

.gnm-s5-btn-sm:hover {
  border-color: var(--s5-accent);
  color: var(--s5-accent);
}

.gnm-s5-group {
  background: var(--s5-bg-muted);
  border: 1px solid var(--s5-border);
  border-radius: 10px;
  padding: 10px 12px 8px;
  margin-bottom: 10px;
}

.gnm-s5-group-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 8px;
}

.gnm-s5-group-title {
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.01em;
  color: var(--s5-text);
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.gnm-s5-badge {
  font-size: 10px;
  font-weight: 600;
  font-family: var(--s5-mono);
  padding: 1px 6px;
  border-radius: 99px;
  background: var(--s5-bg);
  border: 1px solid var(--s5-border);
  color: var(--s5-text-faint);
}

.gnm-s5-check {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 11.5px;
  font-weight: 500;
  color: var(--s5-text-muted);
  cursor: pointer;
  user-select: none;
}

.gnm-s5-check input {
  accent-color: var(--s5-accent);
  margin: 0;
  cursor: pointer;
}

.gnm-s5-row {
  display: grid;
  grid-template-columns: minmax(118px, 1.08fr) minmax(88px, 1.22fr) 50px;
  align-items: center;
  gap: 8px;
  margin-bottom: 6px;
}

.gnm-s5-row:last-child {
  margin-bottom: 0;
}

.gnm-s5-row-label {
  font-size: 12px;
  color: var(--s5-text-muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  cursor: pointer;
}

.gnm-s5-row-label:hover {
  color: var(--s5-text);
}

.gnm-s5-slider-wrap {
  position: relative;
  display: flex;
  align-items: center;
}

.gnm-s5-slider {
  -webkit-appearance: none;
  appearance: none;
  width: 100%;
  height: 5px;
  border-radius: 99px;
  background: var(--s5-track);
  outline: none;
  cursor: pointer;
}

.gnm-s5-slider::-webkit-slider-thumb {
  -webkit-appearance: none;
  appearance: none;
  width: 14px;
  height: 14px;
  border-radius: 50%;
  background: var(--s5-accent);
  border: 2px solid var(--s5-bg-elev);
  box-shadow: 0 1px 4px rgba(0, 0, 0, 0.25);
  transition: transform 0.1s ease;
}

.gnm-s5-slider::-webkit-slider-thumb:hover {
  transform: scale(1.14);
}

.gnm-s5-slider::-moz-range-thumb {
  width: 14px;
  height: 14px;
  border-radius: 50%;
  background: var(--s5-accent);
  border: 2px solid var(--s5-bg-elev);
  box-shadow: 0 1px 4px rgba(0, 0, 0, 0.25);
}

.gnm-s5-val {
  font-family: var(--s5-mono);
  font-size: 11.5px;
  text-align: right;
  color: var(--s5-text-faint);
  font-variant-numeric: tabular-nums;
}

.gnm-s5-val.is-nonzero {
  color: var(--s5-accent);
  font-weight: 600;
}

.gnm-s5-panel-foot {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 9px 14px;
  background: var(--s5-bg-muted);
  border-top: 1px solid var(--s5-border);
  font-size: 11.5px;
  color: var(--s5-text-faint);
}

.gnm-s5-loading {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 8px;
  font-size: 13px;
  color: var(--s5-text-muted);
  background: var(--s5-viewport-bg);
  z-index: 10;
}
`;
    document.head.appendChild(style);
  }

  // ---------------------------------------------------------------------------
  // Color & Shared UV-Seam Buffer Helpers
  // ---------------------------------------------------------------------------
  function srgbToLinear(c) {
    return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  }

  function buildRenderColors(unpacked) {
    const V = unpacked.numVertices;
    const R = unpacked.numUvVertices;
    const remap = unpacked.uvVertexRemap;
    const vcU8 = unpacked.vertexColorsU8;
    const colors = new Float32Array(R * 3);

    if (vcU8 && vcU8.length >= V * 3) {
      for (let i = 0; i < R; i++) {
        const mv = (remap ? remap[i] : i) * 3;
        const rv = i * 3;
        colors[rv] = srgbToLinear(vcU8[mv] / 255.0);
        colors[rv + 1] = srgbToLinear(vcU8[mv + 1] / 255.0);
        colors[rv + 2] = srgbToLinear(vcU8[mv + 2] / 255.0);
      }
      return colors;
    }

    const lr = srgbToLinear(50 / 255);
    const lg = srgbToLinear(156 / 255);
    const lb = srgbToLinear(237 / 255);
    for (let i = 0; i < R; i++) {
      colors[i * 3] = lr;
      colors[i * 3 + 1] = lg;
      colors[i * 3 + 2] = lb;
    }
    return colors;
  }

  function buildPartIndexBuffer(uvTriangles, triIdList) {
    const out = new Uint16Array(triIdList.length * 3);
    for (let i = 0; i < triIdList.length; i++) {
      const t3 = triIdList[i] * 3;
      const d3 = i * 3;
      out[d3] = uvTriangles[t3];
      out[d3 + 1] = uvTriangles[t3 + 1];
      out[d3 + 2] = uvTriangles[t3 + 2];
    }
    return out;
  }

  // ---------------------------------------------------------------------------
  // Main Widget Mount Function
  // ---------------------------------------------------------------------------
  function mount(container, options) {
    const opts = options || {};
    const THREE = opts.THREE || root.THREE;
    const rawData = opts.modelData || root.GNM_DATA;

    if (!container) throw new Error('GNMSec5Demo.mount: container element is required');
    if (!THREE) throw new Error('GNMSec5Demo.mount: THREE is not loaded');

    injectStyles();

    const rootEl = document.createElement('div');
    rootEl.className = 'gnm-s5-root';
    container.innerHTML = '';
    container.appendChild(rootEl);

    const vpCol = document.createElement('div');
    vpCol.className = 'gnm-s5-viewport-col';
    rootEl.appendChild(vpCol);

    const canvasWrap = document.createElement('div');
    canvasWrap.className = 'gnm-s5-canvas-wrap';
    vpCol.appendChild(canvasWrap);

    const loadingEl = document.createElement('div');
    loadingEl.className = 'gnm-s5-loading';
    loadingEl.textContent = rawData
      ? 'Initializing GNM WebGL model…'
      : 'Waiting for GNM model bundle…';
    canvasWrap.appendChild(loadingEl);

    if (!rawData) {
      return {
        dispose: () => { container.innerHTML = ''; },
      };
    }

    // Unpack and initialize pure-JS GNM solver
    const unpacked = unpackModelData(rawData);
    const solver = new GNMSolver(unpacked);

    // Parameter state
    const state = {
      identity: new Float32Array(solver.numIdentity),
      expression: new Float32Array(solver.numExpression),
      poseDeg: new Float32Array(10),
      rotations: new Float32Array(solver.numJoints * 3),
      translation: new Float32Array(3),
      mirrorEyes: false,
      coupleGaze: true,
      shadingMode: 'edgeflow', // 'edgeflow' | 'wireframe'
      internalMode: 'solid',   // 'solid' | 'xray' | 'cutaway'
    };

    // -------------------------------------------------------------------------
    // Viewport HUD Controls (Top Toolbar)
    // -------------------------------------------------------------------------
    const vbarTop = document.createElement('div');
    vbarTop.className = 'gnm-s5-vbar-top';
    vpCol.appendChild(vbarTop);

    const shadingGroup = document.createElement('div');
    shadingGroup.className = 'gnm-s5-vbar-group';
    shadingGroup.setAttribute('role', 'group');
    shadingGroup.setAttribute('aria-label', 'Shading');
    shadingGroup.title = 'Shading';
    shadingGroup.innerHTML = `<span class="gnm-s5-vbar-icon" role="img" title="Shading" aria-label="Shading"><svg viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="9" cy="9" r="6.75"/><ellipse cx="9" cy="9" rx="3.2" ry="6.75"/><path d="M2.5 9h13"/><path d="M3.6 5.6c1.5.75 3.35 1.15 5.4 1.15s3.9-.4 5.4-1.15"/><path d="M3.6 12.4c1.5-.75 3.35-1.15 5.4-1.15s3.9.4 5.4 1.15"/></svg></span>`;
    const shadingBtns = {};
    [
      ['edgeflow', 'Edgeflow'],
      ['wireframe', 'Wireframe'],
    ].forEach(([mode, text]) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'gnm-s5-pill' + (mode === state.shadingMode ? ' is-active' : '');
      btn.textContent = text;
      btn.dataset.mode = mode;
      btn.addEventListener('click', () => setShadingMode(mode));
      shadingGroup.appendChild(btn);
      shadingBtns[mode] = btn;
    });
    vbarTop.appendChild(shadingGroup);

    const internalGroup = document.createElement('div');
    internalGroup.className = 'gnm-s5-vbar-group';
    internalGroup.setAttribute('role', 'group');
    internalGroup.setAttribute('aria-label', 'Internal Parts');
    internalGroup.title = 'Internal Parts';
    internalGroup.innerHTML = `<span class="gnm-s5-vbar-icon" role="img" title="Internal Parts" aria-label="Internal Parts"><svg viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="9 2.3 15.75 5.85 9 9.45 2.3 5.85 9 2.3"/><polyline points="2.3 9.15 9 12.75 15.75 9.15"/><polyline points="2.3 12.45 9 16.05 15.75 12.45"/></svg></span>`;
    const internalBtns = {};
    [
      ['solid', 'Solid'],
      ['xray', 'X-Ray'],
      ['cutaway', 'Cutaway'],
    ].forEach(([mode, text]) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'gnm-s5-pill' + (mode === state.internalMode ? ' is-active' : '');
      btn.textContent = text;
      btn.dataset.mode = mode;
      btn.addEventListener('click', () => setInternalMode(mode));
      internalGroup.appendChild(btn);
      internalBtns[mode] = btn;
    });
    vbarTop.appendChild(internalGroup);

    const vbarBottomLeft = document.createElement('div');
    vbarBottomLeft.className = 'gnm-s5-vbar-bottom-left';
    const resetViewBtn = document.createElement('button');
    resetViewBtn.type = 'button';
    resetViewBtn.className = 'gnm-s5-pill';
    resetViewBtn.dataset.action = 'reset-view';
    resetViewBtn.textContent = 'Reset View';
    resetViewBtn.addEventListener('click', () => resetView(true));
    const resetDivider = document.createElement('span');
    resetDivider.className = 'gnm-s5-vbar-divider';
    resetDivider.setAttribute('aria-hidden', 'true');
    const resetAllBtn = document.createElement('button');
    resetAllBtn.type = 'button';
    resetAllBtn.className = 'gnm-s5-pill';
    resetAllBtn.dataset.action = 'reset-all';
    resetAllBtn.textContent = 'Reset All';
    resetAllBtn.addEventListener('click', () => resetAll(true));
    vbarBottomLeft.appendChild(resetViewBtn);
    vbarBottomLeft.appendChild(resetDivider);
    vbarBottomLeft.appendChild(resetAllBtn);
    vpCol.appendChild(vbarBottomLeft);

    // -------------------------------------------------------------------------
    // Right Control Panel (Tabs: Identity, Expression, Pose)
    // -------------------------------------------------------------------------
    const panelCol = document.createElement('div');
    panelCol.className = 'gnm-s5-panel-col';
    rootEl.appendChild(panelCol);

    const tabsBar = document.createElement('div');
    tabsBar.className = 'gnm-s5-tabs';
    tabsBar.setAttribute('role', 'tablist');
    panelCol.appendChild(tabsBar);

    const panelBody = document.createElement('div');
    panelBody.className = 'gnm-s5-panel-body';
    panelCol.appendChild(panelBody);

    const panelFoot = document.createElement('div');
    panelFoot.className = 'gnm-s5-panel-foot';
    panelFoot.innerHTML = `<span>Double-click any slider to reset to zero</span>`;
    panelCol.appendChild(panelFoot);

    const sliderRefs = {
      identity: new Array(solver.numIdentity),
      expression: new Array(solver.numExpression),
      pose: new Array(10),
    };

    const tabDefs = [
      { id: 'identity', label: 'Identity', count: '10', desc: 'Composite linear shape basis (β, in σ units).' },
      { id: 'expression', label: 'Expression', count: '21', desc: 'Localized face, tongue, and pupil blendshapes (φ).' },
      { id: 'pose', label: 'Pose', count: '10', desc: 'Articulated LBS joint rotations (axis-angle).' },
    ];

    const tabButtons = {};
    const tabPanes = {};

    function activateTab(tabId) {
      Object.keys(tabButtons).forEach((id) => {
        const active = id === tabId;
        tabButtons[id].classList.toggle('is-active', active);
        tabButtons[id].setAttribute('aria-selected', active ? 'true' : 'false');
        tabPanes[id].classList.toggle('is-active', active);
      });
    }

    function formatValue(val, unit) {
      if (unit === '°') {
        const sign = val > 0.05 ? '+' : '';
        return sign + val.toFixed(1) + '°';
      }
      const sign = val > 0.005 ? '+' : '';
      return sign + val.toFixed(2);
    }

    function updateSliderDOM(category, idx, val, unit) {
      const ref = sliderRefs[category][idx];
      if (!ref) return;
      ref.input.value = String(val);
      ref.valEl.textContent = formatValue(val, unit);
      ref.valEl.classList.toggle('is-nonzero', Math.abs(val) > 1e-4);
    }

    function buildGroupCard(group, category) {
      const card = document.createElement('div');
      card.className = 'gnm-s5-group';

      const head = document.createElement('div');
      head.className = 'gnm-s5-group-head';
      head.innerHTML = `<span class="gnm-s5-group-title">${group.title} <span class="gnm-s5-badge">${group.badge}</span></span>`;

      if (group.hasMirrorToggle) {
        const chk = document.createElement('label');
        chk.className = 'gnm-s5-check';
        chk.innerHTML = `<input type="checkbox" /> <span>Mirror Eyes</span>`;
        const inp = chk.querySelector('input');
        inp.checked = state.mirrorEyes;
        inp.addEventListener('change', () => {
          state.mirrorEyes = inp.checked;
          if (state.mirrorEyes) {
            for (let k = 0; k < 5; k++) {
              state.expression[5 + k] = state.expression[k];
              updateSliderDOM('expression', 5 + k, state.expression[5 + k]);
            }
            markMeshDirty();
          }
        });
        head.appendChild(chk);
      }

      if (group.hasCoupleToggle) {
        const chk = document.createElement('label');
        chk.className = 'gnm-s5-check';
        chk.innerHTML = `<input type="checkbox" /> <span>Couple Eye Gaze</span>`;
        const inp = chk.querySelector('input');
        inp.checked = state.coupleGaze;
        inp.addEventListener('change', () => {
          state.coupleGaze = inp.checked;
          if (state.coupleGaze) {
            state.poseDeg[8] = state.poseDeg[6];
            state.poseDeg[9] = state.poseDeg[7];
            updateSliderDOM('pose', 8, state.poseDeg[8], '°');
            updateSliderDOM('pose', 9, state.poseDeg[9], '°');
            syncPoseRotations();
            markMeshDirty();
          }
        });
        head.appendChild(chk);
      }

      card.appendChild(head);

      group.items.forEach((item) => {
        const row = document.createElement('div');
        row.className = 'gnm-s5-row';

        const lbl = document.createElement('label');
        lbl.className = 'gnm-s5-row-label';
        lbl.textContent = item.label;
        lbl.title = `${item.key} (double-click to reset)`;

        const wrap = document.createElement('div');
        wrap.className = 'gnm-s5-slider-wrap';

        const input = document.createElement('input');
        input.type = 'range';
        input.className = 'gnm-s5-slider';
        input.min = String(item.min);
        input.max = String(item.max);
        input.step = String(item.step);
        input.value = String(item.def);
        input.dataset.paramKey = item.key;

        const valEl = document.createElement('span');
        valEl.className = 'gnm-s5-val';
        valEl.textContent = formatValue(item.def, item.unit);

        const setSingleValue = (v) => {
          cancelAnim();
          if (category === 'identity') {
            state.identity[item.index] = v;
            updateSliderDOM('identity', item.index, v);
          } else if (category === 'expression') {
            state.expression[item.index] = v;
            updateSliderDOM('expression', item.index, v);
            if (state.mirrorEyes && item.mirrorPartner !== undefined) {
              state.expression[item.mirrorPartner] = v;
              updateSliderDOM('expression', item.mirrorPartner, v);
            }
          } else if (category === 'pose') {
            state.poseDeg[item.index] = v;
            updateSliderDOM('pose', item.index, v, '°');
            if (state.coupleGaze && item.couplePartner !== undefined) {
              state.poseDeg[item.couplePartner] = v;
              updateSliderDOM('pose', item.couplePartner, v, '°');
            }
            syncPoseRotations();
          }
          markMeshDirty();
        };

        input.addEventListener('input', () => setSingleValue(parseFloat(input.value)));
        input.addEventListener('dblclick', () => setSingleValue(item.def));
        lbl.addEventListener('dblclick', () => setSingleValue(item.def));

        wrap.appendChild(input);
        row.appendChild(lbl);
        row.appendChild(wrap);
        row.appendChild(valEl);
        card.appendChild(row);

        sliderRefs[category][item.index] = { input: input, valEl: valEl, item: item };
      });

      return card;
    }

    tabDefs.forEach((t, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'gnm-s5-tab' + (idx === 0 ? ' is-active' : '');
      btn.setAttribute('role', 'tab');
      btn.setAttribute('aria-selected', idx === 0 ? 'true' : 'false');
      btn.innerHTML = `${t.label} <span class="gnm-s5-tab-count">${t.count}</span>`;
      btn.addEventListener('click', () => activateTab(t.id));
      tabsBar.appendChild(btn);
      tabButtons[t.id] = btn;

      const pane = document.createElement('div');
      pane.className = 'gnm-s5-pane' + (idx === 0 ? ' is-active' : '');
      pane.setAttribute('role', 'tabpanel');

      const paneHead = document.createElement('div');
      paneHead.className = 'gnm-s5-pane-head';
      paneHead.innerHTML = `<span class="gnm-s5-pane-desc">${t.desc}</span>`;
      const resetTabBtn = document.createElement('button');
      resetTabBtn.type = 'button';
      resetTabBtn.className = 'gnm-s5-btn-sm';
      resetTabBtn.textContent = `Reset ${t.label}`;
      resetTabBtn.addEventListener('click', () => resetCategory(t.id, true));
      paneHead.appendChild(resetTabBtn);
      pane.appendChild(paneHead);

      const groups = t.id === 'identity' ? IDENTITY_GROUPS : (t.id === 'expression' ? EXPRESSION_GROUPS : POSE_GROUPS);
      groups.forEach((g) => pane.appendChild(buildGroupCard(g, t.id)));

      panelBody.appendChild(pane);
      tabPanes[t.id] = pane;
    });

    // -------------------------------------------------------------------------
    // Pose Degrees -> Axis-Angle Radians Synchronization
    // -------------------------------------------------------------------------
    function syncPoseRotations() {
      const d = state.poseDeg;
      const r = state.rotations;
      eulerYXZToAxisAngle(d[0] * DEG2RAD, d[1] * DEG2RAD, d[2] * DEG2RAD, r, 0); // neck
      eulerYXZToAxisAngle(d[3] * DEG2RAD, d[4] * DEG2RAD, d[5] * DEG2RAD, r, 3); // head
      eulerYXZToAxisAngle(d[6] * DEG2RAD, d[7] * DEG2RAD, 0, r, 6);              // left_eye
      eulerYXZToAxisAngle(d[8] * DEG2RAD, d[9] * DEG2RAD, 0, r, 9);              // right_eye
    }

    // -------------------------------------------------------------------------
    // Three.js Scene & Shared UV-Seam-Free Multi-Part Geometry
    // -------------------------------------------------------------------------
    const scene = new THREE.Scene();

    const width0 = canvasWrap.clientWidth || 680;
    const height0 = canvasWrap.clientHeight || 620;
    const camera = new THREE.PerspectiveCamera(30, width0 / height0, 0.02, 20.0);

    const centerArr = (rawData.coordinateConvention && rawData.coordinateConvention.templateCenter) || [0.0, 0.245, 0.032];
    const DEFAULT_TARGET = new THREE.Vector3(centerArr[0], centerArr[1] - 0.004, centerArr[2]);
    const DEFAULT_CAM_POS = new THREE.Vector3(centerArr[0] + 0.06, centerArr[1] + 0.015, centerArr[2] + 0.78);
    camera.position.copy(DEFAULT_CAM_POS);

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      powerPreference: 'high-performance',
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width0, height0, false);
    if (THREE.sRGBEncoding !== undefined && 'outputEncoding' in renderer) {
      renderer.outputEncoding = THREE.sRGBEncoding;
    } else if (THREE.SRGBColorSpace !== undefined && 'outputColorSpace' in renderer) {
      renderer.outputColorSpace = THREE.SRGBColorSpace;
    }
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    canvasWrap.appendChild(renderer.domElement);

    const controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.target.copy(DEFAULT_TARGET);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.rotateSpeed = 0.78;
    controls.zoomSpeed = 0.9;
    controls.panSpeed = 0.65;
    controls.minDistance = 0.22;
    controls.maxDistance = 1.7;
    controls.update();

    // Studio 3-point lighting
    const hemiLight = new THREE.HemisphereLight(0xf8fbff, 0xcbd5e1, 0.72);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xfffaf2, 1.05);
    keyLight.position.set(1.1, 1.5, 1.9);
    scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0xdbeafe, 0.48);
    fillLight.position.set(-1.5, 0.4, 1.1);
    scene.add(fillLight);

    const rimLight = new THREE.DirectionalLight(0xe0f2fe, 0.52);
    rimLight.position.set(-0.6, 1.2, -1.6);
    scene.add(rimLight);

    // GNM edgeflow texture (Three.js default flipY = true matches unpacked.uvCoords)
    let edgeflowTexture = null;
    if (rawData.edgeflowTextureDataUrl) {
      const texLoader = new THREE.TextureLoader();
      edgeflowTexture = texLoader.load(rawData.edgeflowTextureDataUrl, () => {
        needsRender = true;
      });
      if (THREE.sRGBEncoding !== undefined && 'encoding' in edgeflowTexture) {
        edgeflowTexture.encoding = THREE.sRGBEncoding;
      }
      edgeflowTexture.anisotropy = Math.min(renderer.capabilities.getMaxAnisotropy(), 8);
      edgeflowTexture.flipY = true;
    }

    // Shared GPU vertex buffers (18,437 vertices = 17,821 base + 616 UV seam duplicates)
    const numBaseVerts = solver.numVertices;
    const numRenderVerts = unpacked.numUvVertices;
    const uvRemap = unpacked.uvVertexRemap;

    const renderPosArray = new Float32Array(numRenderVerts * 3);
    const renderNormArray = new Float32Array(numRenderVerts * 3);
    const renderColorArray = buildRenderColors(unpacked);

    const sharedPosAttr = new THREE.BufferAttribute(renderPosArray, 3);
    sharedPosAttr.setUsage(THREE.DynamicDrawUsage);
    const sharedNormAttr = new THREE.BufferAttribute(renderNormArray, 3);
    sharedNormAttr.setUsage(THREE.DynamicDrawUsage);
    const sharedColorAttr = new THREE.BufferAttribute(renderColorArray, 3);
    const sharedUvAttr = unpacked.uvCoords ? new THREE.BufferAttribute(unpacked.uvCoords, 2) : null;

    function syncSharedRenderBuffers(modelVerts, modelNormals) {
      // Base 17,821 vertices map 1:1 (single fast native memcpy!)
      renderPosArray.set(modelVerts);
      renderNormArray.set(modelNormals);
      // Only 616 UV-seam duplicate vertices to copy
      if (uvRemap && numRenderVerts > numBaseVerts) {
        for (let i = numBaseVerts; i < numRenderVerts; i++) {
          const mv = uvRemap[i] * 3;
          const rv = i * 3;
          renderPosArray[rv] = modelVerts[mv];
          renderPosArray[rv + 1] = modelVerts[mv + 1];
          renderPosArray[rv + 2] = modelVerts[mv + 2];
          renderNormArray[rv] = modelNormals[mv];
          renderNormArray[rv + 1] = modelNormals[mv + 1];
          renderNormArray[rv + 2] = modelNormals[mv + 2];
        }
      }
      sharedPosAttr.needsUpdate = true;
      sharedNormAttr.needsUpdate = true;
    }

    // Evaluate neutral bind pose once to populate GPU buffers
    const initVerts = solver.evaluate(state.identity, state.expression, state.rotations, state.translation);
    const initNormals = solver.computeVertexNormals();
    syncSharedRenderBuffers(initVerts, initNormals);

    // Materials (edgeflow texture on skin only; clean vertex colors on internal parts)
    const skinLeftMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      map: edgeflowTexture,
      roughness: 0.54,
      metalness: 0.03,
      side: THREE.FrontSide,
    });
    const skinRightMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      map: edgeflowTexture,
      roughness: 0.54,
      metalness: 0.03,
      side: THREE.FrontSide,
    });
    const teethMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      map: null,
      roughness: 0.28,
      metalness: 0.04,
      side: THREE.DoubleSide,
    });
    const tongueMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      map: null,
      roughness: 0.42,
      metalness: 0.02,
      side: THREE.DoubleSide,
    });
    const eyeballsMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      map: null,
      roughness: 0.14,
      metalness: 0.08,
      side: THREE.FrontSide,
    });
    const wireMat = new THREE.MeshBasicMaterial({
      color: SCENE_CFG.wireColor,
      wireframe: true,
      transparent: true,
      opacity: SCENE_CFG.wireOpacity,
      depthTest: true,
    });

    const PART_MATERIALS = {
      skin_left: skinLeftMat,
      skin_right: skinRightMat,
      teeth: teethMat,
      tongue: tongueMat,
      eyeballs: eyeballsMat,
    };

    const headGroup = new THREE.Group();
    scene.add(headGroup);

    const partMeshes = {};
    const wireMeshes = {};

    ['skin_left', 'skin_right', 'teeth', 'tongue', 'eyeballs'].forEach((partKey) => {
      const triIds = unpacked.partTriangles[partKey];
      if (!triIds || triIds.length === 0) return;

      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', sharedPosAttr);
      geom.setAttribute('normal', sharedNormAttr);
      geom.setAttribute('color', sharedColorAttr);
      if (sharedUvAttr && (partKey === 'skin_left' || partKey === 'skin_right')) {
        geom.setAttribute('uv', sharedUvAttr);
      }
      const idxBuf = buildPartIndexBuffer(unpacked.uvTriangles, triIds);
      geom.setIndex(new THREE.BufferAttribute(idxBuf, 1));

      const mat = PART_MATERIALS[partKey];
      const mesh = new THREE.Mesh(geom, mat);
      mesh.name = partKey;
      mesh.frustumCulled = false;
      headGroup.add(mesh);
      partMeshes[partKey] = { mesh: mesh, geometry: geom, material: mat };

      const wire = new THREE.Mesh(geom, wireMat);
      wire.name = partKey + '_wire';
      wire.visible = false;
      wire.frustumCulled = false;
      headGroup.add(wire);
      wireMeshes[partKey] = wire;
    });

    loadingEl.remove();

    // -------------------------------------------------------------------------
    // Visual Modes: Shading (Edgeflow / Wireframe) & Internal Parts
    // -------------------------------------------------------------------------
    function applyMaterialStates() {
      const sMode = state.shadingMode;
      const iMode = state.internalMode;

      const useEdgeflow = sMode === 'edgeflow' && !!edgeflowTexture;
      const useWire = sMode === 'wireframe';
      const isXRay = iMode === 'xray';
      const isCutaway = iMode === 'cutaway';

      if (partMeshes.skin_left) {
        const m = skinLeftMat;
        m.map = useEdgeflow ? edgeflowTexture : null;
        m.transparent = isXRay;
        m.opacity = isXRay ? 0.24 : 1.0;
        m.depthWrite = !isXRay;
        m.side = isCutaway ? THREE.DoubleSide : THREE.FrontSide;
        m.polygonOffset = useWire;
        m.polygonOffsetFactor = 1;
        m.polygonOffsetUnits = 1;
        m.needsUpdate = true;
        partMeshes.skin_left.mesh.renderOrder = isXRay ? 2 : 0;
        partMeshes.skin_left.mesh.visible = true;
      }

      if (partMeshes.skin_right) {
        const m = skinRightMat;
        m.map = useEdgeflow ? edgeflowTexture : null;
        m.transparent = isXRay;
        m.opacity = isXRay ? 0.24 : 1.0;
        m.depthWrite = !isXRay;
        m.side = THREE.FrontSide;
        m.polygonOffset = useWire;
        m.polygonOffsetFactor = 1;
        m.polygonOffsetUnits = 1;
        m.needsUpdate = true;
        partMeshes.skin_right.mesh.renderOrder = isXRay ? 2 : 0;
        partMeshes.skin_right.mesh.visible = !isCutaway;
      }

      // Highlight internal organs distinctly in X-Ray / Cutaway while staying crisp in Solid
      if (partMeshes.teeth) {
        teethMat.color.setHex(isXRay || isCutaway ? 0xfff5dc : 0xffffff);
        teethMat.emissive.setHex(isXRay ? 0x1e1a12 : 0x000000);
        teethMat.polygonOffset = useWire;
        teethMat.polygonOffsetFactor = 1;
        teethMat.polygonOffsetUnits = 1;
        teethMat.needsUpdate = true;
        partMeshes.teeth.mesh.renderOrder = 1;
      }
      if (partMeshes.tongue) {
        tongueMat.color.setHex(isXRay || isCutaway ? 0xff8c94 : 0xffffff);
        tongueMat.emissive.setHex(isXRay ? 0x260b10 : 0x000000);
        tongueMat.polygonOffset = useWire;
        tongueMat.polygonOffsetFactor = 1;
        tongueMat.polygonOffsetUnits = 1;
        tongueMat.needsUpdate = true;
        partMeshes.tongue.mesh.renderOrder = 1;
      }
      if (partMeshes.eyeballs) {
        eyeballsMat.color.setHex(0xffffff);
        eyeballsMat.emissive.setHex(isXRay ? 0x0c1522 : 0x000000);
        eyeballsMat.polygonOffset = useWire;
        eyeballsMat.polygonOffsetFactor = 1;
        eyeballsMat.polygonOffsetUnits = 1;
        eyeballsMat.needsUpdate = true;
        partMeshes.eyeballs.mesh.renderOrder = 1;
      }

      Object.keys(wireMeshes).forEach((k) => {
        const w = wireMeshes[k];
        w.visible = useWire && (!partMeshes[k] || partMeshes[k].mesh.visible);
        w.renderOrder = 3;
      });

      needsRender = true;
    }

    function setShadingMode(mode) {
      const resolved = mode === 'wireframe' ? 'wireframe' : 'edgeflow';
      state.shadingMode = resolved;
      Object.keys(shadingBtns).forEach((k) => {
        shadingBtns[k].classList.toggle('is-active', k === resolved);
      });
      applyMaterialStates();
    }

    function setInternalMode(mode) {
      state.internalMode = mode;
      Object.keys(internalBtns).forEach((k) => {
        internalBtns[k].classList.toggle('is-active', k === mode);
      });
      applyMaterialStates();
    }

    function applySceneLighting() {
      hemiLight.color.setHex(SCENE_CFG.hemiSky);
      hemiLight.groundColor.setHex(SCENE_CFG.hemiGround);
      hemiLight.intensity = SCENE_CFG.hemiIntensity;
      keyLight.intensity = SCENE_CFG.keyIntensity;
      fillLight.intensity = SCENE_CFG.fillIntensity;
      rimLight.intensity = SCENE_CFG.rimIntensity;
      wireMat.color.setHex(SCENE_CFG.wireColor);
      wireMat.opacity = SCENE_CFG.wireOpacity;
      needsRender = true;
    }

    // -------------------------------------------------------------------------
    // Parameter & Camera Animation
    // -------------------------------------------------------------------------
    let activeAnim = null;
    let cameraAnim = null;

    function cancelAnim() {
      activeAnim = null;
    }

    function animateToParams(targetId, targetEx, targetPoseDeg, durationMs) {
      const dur = durationMs || 280;
      const startId = new Float32Array(state.identity);
      const startEx = new Float32Array(state.expression);
      const startPose = new Float32Array(state.poseDeg);
      const goalId = targetId ? new Float32Array(targetId) : startId;
      const goalEx = targetEx ? new Float32Array(targetEx) : startEx;
      const goalPose = targetPoseDeg ? new Float32Array(targetPoseDeg) : startPose;

      activeAnim = {
        t0: performance.now(),
        dur: dur,
        startId: startId,
        startEx: startEx,
        startPose: startPose,
        goalId: goalId,
        goalEx: goalEx,
        goalPose: goalPose,
      };
      needsRender = true;
    }

    function syncAllSlidersDOM() {
      for (let i = 0; i < state.identity.length; i++) {
        updateSliderDOM('identity', i, state.identity[i]);
      }
      for (let i = 0; i < state.expression.length; i++) {
        updateSliderDOM('expression', i, state.expression[i]);
      }
      for (let i = 0; i < state.poseDeg.length; i++) {
        updateSliderDOM('pose', i, state.poseDeg[i], '°');
      }
    }

    function resetCategory(category, animate) {
      const zerosId = category === 'identity' ? new Float32Array(solver.numIdentity) : null;
      const zerosEx = category === 'expression' ? new Float32Array(solver.numExpression) : null;
      const zerosPose = category === 'pose' ? new Float32Array(10) : null;
      if (animate) {
        animateToParams(zerosId, zerosEx, zerosPose, 240);
      } else {
        if (zerosId) state.identity.fill(0);
        if (zerosEx) state.expression.fill(0);
        if (zerosPose) { state.poseDeg.fill(0); syncPoseRotations(); }
        syncAllSlidersDOM();
        markMeshDirty();
      }
    }

    function resetAll(animate) {
      const zerosId = new Float32Array(solver.numIdentity);
      const zerosEx = new Float32Array(solver.numExpression);
      const zerosPose = new Float32Array(10);
      if (animate) {
        animateToParams(zerosId, zerosEx, zerosPose, 260);
      } else {
        cancelAnim();
        state.identity.fill(0);
        state.expression.fill(0);
        state.poseDeg.fill(0);
        syncPoseRotations();
        syncAllSlidersDOM();
        markMeshDirty();
      }
    }

    function resetView(animate) {
      if (!animate) {
        cameraAnim = null;
        camera.position.copy(DEFAULT_CAM_POS);
        controls.target.copy(DEFAULT_TARGET);
        controls.update();
        needsRender = true;
        return;
      }
      cameraAnim = {
        t0: performance.now(),
        dur: 320,
        startPos: camera.position.clone(),
        startTarget: controls.target.clone(),
      };
      needsRender = true;
    }

    // -------------------------------------------------------------------------
    // Render & Update Loop (Zero per-frame allocations in hot path)
    // -------------------------------------------------------------------------
    let meshDirty = false;
    let needsRender = true;
    let disposed = false;
    let rafId = 0;

    function markMeshDirty() {
      meshDirty = true;
      needsRender = true;
    }

    function updateMeshGeometry() {
      const verts = solver.evaluate(state.identity, state.expression, state.rotations, state.translation);
      const norms = solver.computeVertexNormals();
      syncSharedRenderBuffers(verts, norms);
      meshDirty = false;
    }

    controls.addEventListener('change', () => {
      needsRender = true;
    });
    controls.addEventListener('start', () => {
      cameraAnim = null;
    });

    const resizeObserver = typeof ResizeObserver !== 'undefined'
      ? new ResizeObserver(() => {
        const w = canvasWrap.clientWidth;
        const h = canvasWrap.clientHeight;
        if (w > 0 && h > 0) {
          camera.aspect = w / h;
          camera.updateProjectionMatrix();
          renderer.setSize(w, h, false);
          needsRender = true;
        }
      })
      : null;
    if (resizeObserver) resizeObserver.observe(canvasWrap);

    function tick(now) {
      if (disposed) return;
      rafId = requestAnimationFrame(tick);

      if (activeAnim) {
        const rawT = Math.min(1.0, (now - activeAnim.t0) / activeAnim.dur);
        const ease = 1.0 - Math.pow(1.0 - rawT, 3);
        for (let i = 0; i < state.identity.length; i++) {
          state.identity[i] = activeAnim.startId[i] + (activeAnim.goalId[i] - activeAnim.startId[i]) * ease;
        }
        for (let i = 0; i < state.expression.length; i++) {
          state.expression[i] = activeAnim.startEx[i] + (activeAnim.goalEx[i] - activeAnim.startEx[i]) * ease;
        }
        for (let i = 0; i < state.poseDeg.length; i++) {
          state.poseDeg[i] = activeAnim.startPose[i] + (activeAnim.goalPose[i] - activeAnim.startPose[i]) * ease;
        }
        syncPoseRotations();
        syncAllSlidersDOM();
        meshDirty = true;
        needsRender = true;
        if (rawT >= 1.0) activeAnim = null;
      }

      if (cameraAnim) {
        const rawT = Math.min(1.0, (now - cameraAnim.t0) / cameraAnim.dur);
        const ease = 1.0 - Math.pow(1.0 - rawT, 3);
        camera.position.lerpVectors(cameraAnim.startPos, DEFAULT_CAM_POS, ease);
        controls.target.lerpVectors(cameraAnim.startTarget, DEFAULT_TARGET, ease);
        needsRender = true;
        if (rawT >= 1.0) cameraAnim = null;
      }

      const controlsMoved = controls.update();
      if (controlsMoved) needsRender = true;

      if (meshDirty) {
        updateMeshGeometry();
      }

      if (needsRender) {
        renderer.render(scene, camera);
        needsRender = false;
      }
    }

    applySceneLighting();
    applyMaterialStates();
    rafId = requestAnimationFrame(tick);

    return {
      solver: solver,
      setShadingMode: setShadingMode,
      setInternalMode: setInternalMode,
      resetAll: (anim) => resetAll(anim !== false),
      resetView: (anim) => resetView(anim !== false),
      getState: () => ({
        identity: Array.from(state.identity),
        expression: Array.from(state.expression),
        poseDeg: Array.from(state.poseDeg),
        rotations: Array.from(state.rotations),
        shadingMode: state.shadingMode,
        internalMode: state.internalMode,
        mirrorEyes: state.mirrorEyes,
        coupleGaze: state.coupleGaze,
      }),
      setState: (next) => {
        cancelAnim();
        if (next.identity) state.identity.set(next.identity);
        if (next.expression) state.expression.set(next.expression);
        if (next.poseDeg) state.poseDeg.set(next.poseDeg);
        syncPoseRotations();
        syncAllSlidersDOM();
        markMeshDirty();
      },
      renderNow: () => {
        if (meshDirty) updateMeshGeometry();
        controls.update();
        renderer.render(scene, camera);
        needsRender = false;
      },
      dispose: () => {
        disposed = true;
        if (rafId) cancelAnimationFrame(rafId);
        if (resizeObserver) resizeObserver.disconnect();
        controls.dispose();
        renderer.dispose();
        Object.keys(partMeshes).forEach((k) => {
          partMeshes[k].geometry.dispose();
          partMeshes[k].material.dispose();
        });
        wireMat.dispose();
        if (edgeflowTexture) edgeflowTexture.dispose();
        container.innerHTML = '';
      },
    };
  }

  const api = {
    mount: mount,
    GNMSolver: GNMSolver,
    unpackModelData: unpackModelData,
    eulerYXZToAxisAngle: eulerYXZToAxisAngle,
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  } else {
    root.GNMSec5Demo = api;
  }
})(typeof window !== 'undefined' ? window : globalThis);
