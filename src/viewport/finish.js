import * as T from 'three';

const vertex = `
  attribute float rigHighlight;
  varying float selectedPart;
  attribute vec4 ambientField;
  attribute vec3 pigment;
  varying vec4 field;
  varying vec3 n;
  varying vec3 tint;
  varying vec2 texcoord;
  varying vec3 viewDir;
  uniform mat3 worldToView;
  void main(){
    n = normalMatrix * normal;
    field = vec4(ambientField.x, worldToView * ambientField.yzw);
    selectedPart = rigHighlight;
    tint = pigment;
    texcoord = uv;
    vec4 mvPos = modelViewMatrix * vec4(position, 1.);
    viewDir = normalize(-mvPos.xyz);
    gl_Position = projectionMatrix * mvPos;
  }
`;

const fragment = `
  varying vec3 n;
  varying vec3 tint;
  varying vec2 texcoord;
  varying vec4 field;
  varying float selectedPart;
  varying vec3 viewDir;
  uniform sampler2D photo;
  uniform float photographic;
  uniform float shadowRelief;
  uniform float eye;
  uniform vec3 stone;
  uniform vec3 lightDir;
  uniform float sceneLum;
  float panel(float x, float softness){
    return (x + sqrt(x*x + softness)) * .5;
  }
  void main(){
    vec3 N = normalize(n);
    if(!gl_FrontFacing) N = -N;
    vec3 L = normalize(lightDir);
    vec3 B = normalize(vec3(.76,.04,.64));
    vec3 R = normalize(vec3(.70,.55,-.63));
    vec3 H = normalize(L + vec3(0,0,1));
    float occlusion = clamp(field.x,0.,1.);
    float shadow = clamp(occlusion + 1.45*dot(field.yzw,L),0.,1.);
    float sky = N.y*.5+.5;
    float rim = pow(1.-clamp(N.z,0.,1.),3.);
    float key = panel(dot(N,L), .053);
    float lumGain = mix(.62, 1.28, clamp(sceneLum, 0., 1.));
    vec3 light = mix(vec3(.092,.075,.065),vec3(.181,.194,.212),sky);
    light += vec3(.126,.148,.19) * panel(dot(N,B),.13);
    light += vec3(.051,.041,.034) * max(-N.y,0.);
    light += vec3(.99,.945,.88) * key * (1. - .76*shadow);
    light += vec3(.83,.90,1.) * panel(dot(N,R),.027) * (.46 + .42*rim);
    light += vec3(.98,.95,.92) * (.068*rim);
    light *= pow(max(.15,1.-.90*occlusion),1.55) * lumGain;
    vec3 pigmentColor = tint;
    #ifdef WITH_TEXTURE
      vec4 px = texture2D(photo,texcoord);
      pigmentColor *= px.rgb;
    #endif
    vec3 materialColor = mix(stone, vec3(1.),photographic) * pigmentColor;
    float ndh = max(0.,dot(N,H));
    float sheen = (.067*pow(ndh,13.)+.026*pow(ndh,42.))*(1.-shadow);
    vec3 c = materialColor * light * mix(1.,1.25,photographic);
    if (shadowRelief > 0.) {
      c = materialColor * mix(light*1.25, vec3(1.), shadowRelief);
    }
    c += vec3(1.,.99,.96)*sheen*mix(1.,.28,photographic);
    c += eye*vec3(.51,.55,.59)*pow(ndh,420.);
    vec3 excess = max(c-vec3(.77),vec3(0.));
    c = min(c,vec3(.77)) + excess/(1.+excess*4.34);
    c = mix(c, materialColor, smoothstep(.53,1.,shadowRelief));
    gl_FragColor = vec4(mix(c,c*vec3(1.,.52,.30)+vec3(.105,.026,.008),.69*selectedPart),1.);
    #include <colorspace_fragment>
  }
`;

// Dedicated photorealistic dual-polar eye shader:
// - Real-time corneal Snell refraction parallax (IOR ~1.376) over recessed iris chamber
// - Real-time nonlinear collarette-preserving radial pupil dilation/constriction
// - Normal-mapped stromal fiber relief + opposing-side trans-illumination glow
// - Soft scleral subsurface wrap lighting
const ocularEyeFragment = `
  varying vec3 n;
  varying vec3 tint;
  varying vec2 texcoord;
  varying vec4 field;
  varying float selectedPart;
  varying vec3 viewDir;
  uniform sampler2D photo;
  uniform sampler2D eyeNormalMap;
  uniform float photographic;
  uniform float shadowRelief;
  uniform vec3 stone;
  uniform vec3 lightDir;
  uniform float sceneLum;
  uniform float pupilRatioL;
  uniform float pupilRatioR;
  uniform float corneaRefract;
  uniform float corneaIOR;
  uniform float hasNormalMap;

  const float UV_PUPIL_R = 0.0505;
  const float UV_IRIS_R  = 0.1855;

  float panel(float x, float softness){
    return (x + sqrt(x*x + softness)) * .5;
  }

  void main(){
    vec3 N = normalize(n);
    if(!gl_FrontFacing) N = -N;
    vec3 V = vec3(0., 0., 1.); // Orthographic studio viewer camera looks along -Z
    vec3 L = normalize(lightDir);

    // Determine which half of dual-eye polar atlas this fragment belongs to
    bool isRight = texcoord.x >= 0.5;
    float uBase = isRight ? 0.5 : 0.0;
    vec2 localUV = vec2((texcoord.x - uBase) * 2.0, texcoord.y);
    vec2 centered = localUV - vec2(0.5, 0.5);
    float rRaw = length(centered);

    // 1. Angle-dependent Snell corneal refraction parallax inside the iris dome
    float irisMask = 1.0 - smoothstep(UV_IRIS_R * 0.94, UV_IRIS_R * 1.04, rRaw);
    vec2 refractedCentered = centered;
    if (irisMask > 0.001 && corneaRefract > 0.001) {
      // Snell's law tangential shift of underlying iris behind anterior chamber
      float eta = 1.0 / max(corneaIOR, 1.15);
      vec3 refr = refract(-V, N, eta);
      // Offset scaled by optical chamber depth ratio (~0.022 in UV units)
      vec2 parallax = vec2(refr.x, -refr.y) * (0.026 * corneaRefract * irisMask);
      // Slight corneal lens magnification (~4.5%)
      refractedCentered = centered * mix(1.0, 0.955, irisMask * clamp(corneaRefract, 0., 1.2)) + parallax;
    }

    // 2. Nonlinear radial pupil dilation/constriction remapping (stationary limbus!)
    float pRatio = isRight ? pupilRatioR : pupilRatioL;
    float rP = clamp(UV_PUPIL_R * pRatio, 0.024, UV_IRIS_R * 0.78);
    float rCur = length(refractedCentered);
    vec2 finalLocalUV = vec2(0.5) + refractedCentered;
    if (rCur > 1e-5 && rCur < UV_IRIS_R) {
      float rMapped;
      if (rCur <= rP) {
        rMapped = (rCur / max(rP, 1e-4)) * UV_PUPIL_R;
      } else {
        float uCur = clamp((rCur - rP) / max(UV_IRIS_R - rP, 1e-4), 0.0, 1.0);
        // Inverse nonlinear mapping preserving collarette ring
        float alpha = (rP > UV_PUPIL_R) ? -0.11 : 0.08;
        float uSrc = clamp(uCur + alpha * sin(3.14159265 * uCur) * pow(1.0 - uCur, 0.7), 0.0, 1.0);
        rMapped = UV_PUPIL_R + uSrc * (UV_IRIS_R - UV_PUPIL_R);
      }
      finalLocalUV = vec2(0.5) + (refractedCentered / rCur) * rMapped;
    }
    vec2 sampleUV = vec2(uBase + clamp(finalLocalUV.x, 0.002, 0.998) * 0.5, clamp(finalLocalUV.y, 0.002, 0.998));

    vec3 albedo = tint;
    #ifdef WITH_TEXTURE
      albedo *= texture2D(photo, sampleUV).rgb;
    #endif

    // Perturb normal with high-res iris stromal normal map
    vec3 Nsurf = N;
    if (hasNormalMap > 0.5 && photographic > 0.5) {
      vec3 nm = texture2D(eyeNormalMap, sampleUV).xyz * 2.0 - 1.0;
      vec3 up = abs(N.y) < 0.98 ? vec3(0., 1., 0.) : vec3(1., 0., 0.);
      vec3 Tvec = normalize(cross(up, N));
      vec3 Bvec = cross(N, Tvec);
      float nScale = mix(0.28, 0.92, irisMask);
      Nsurf = normalize(N + (Tvec * nm.x + Bvec * nm.y) * nScale);
    }

    float occlusion = clamp(field.x, 0., 1.);
    float shadow = clamp(occlusion + 1.25 * dot(field.yzw, L), 0., 1.);
    float lumGain = mix(.62, 1.28, clamp(sceneLum, 0., 1.));

    // Scleral subsurface scatter wrap vs crisp concave iris lighting
    float ndl = dot(Nsurf, L);
    float wrapSclera = clamp((ndl + 0.42) / 1.42, 0., 1.);
    float irisLit = panel(ndl, 0.08);
    // Real human iris exhibits trans-illumination glow on the side OPPOSITE the key light
    vec2 radialDir = rCur > 1e-4 ? normalize(refractedCentered) : vec2(0., 0.);
    float causticOpposite = clamp(dot(radialDir, normalize(vec2(-L.x, L.y))), 0., 1.);
    float irisCaustic = irisMask * smoothstep(rP * 1.05, UV_IRIS_R * 0.85, rCur) * pow(causticOpposite, 2.2) * 0.48;

    float keyTerm = mix(wrapSclera, irisLit, irisMask);
    vec3 light = vec3(0.24, 0.245, 0.26) + vec3(0.96, 0.93, 0.89) * keyTerm * (1.0 - 0.58 * shadow);
    light += vec3(0.22, 0.24, 0.28) * panel(dot(Nsurf, normalize(vec3(0.75, 0.1, 0.65))), 0.14);
    // Warm subsurface scatter tint inside sclera shadow terminator
    vec3 sssTint = (1.0 - irisMask) * vec3(0.11, 0.035, 0.025) * clamp(1.0 - ndl, 0., 1.) * (1.0 - occlusion);
    light = (light + sssTint + vec3(1.0, 0.95, 0.86) * irisCaustic) * pow(max(0.26, 1.0 - 0.72 * occlusion), 1.25) * lumGain;

    vec3 materialColor = mix(stone, vec3(1.), photographic) * albedo;
    vec3 c = materialColor * light;
    if (shadowRelief > 0.) {
      c = materialColor * mix(light, vec3(1.05), shadowRelief * 0.75);
    }
    // Gentle moist scleral sheen under the cornea
    vec3 H = normalize(L + V);
    float ndh = max(0., dot(Nsurf, H));
    c += (1.0 - irisMask) * vec3(0.28, 0.29, 0.31) * pow(ndh, 160.) * photographic;

    vec3 excess = max(c - vec3(.82), vec3(0.));
    c = min(c, vec3(.82)) + excess / (1. + excess * 3.8);
    gl_FragColor = vec4(mix(c, c * vec3(1., .52, .30) + vec3(.105, .026, .008), .69 * selectedPart), 1.);
    #include <colorspace_fragment>
  }
`;

const corneaVertex = `
  varying vec3 n;
  void main(){
    n = normalMatrix * normal;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
  }
`;

// Physically inspired corneal reflection shader (IOR ~1.376 Schlick Fresnel + live light catchlights)
const corneaFragment = `
  varying vec3 n;
  uniform vec3 lightDir;
  uniform float corneaReflect;
  uniform float corneaIOR;
  uniform float sceneLum;
  void main(){
    vec3 N = normalize(n);
    vec3 V = vec3(0., 0., 1.);
    vec3 L1 = normalize(lightDir);
    vec3 L2 = normalize(vec3(-L1.x * 0.85, max(0.22, L1.y * 0.65), max(0.35, L1.z)));
    vec3 R = reflect(-V, N);

    // Schlick Fresnel for cornea IOR = 1.376 (F0 ~ 0.025)
    float f0 = pow((1.0 - corneaIOR) / (1.0 + corneaIOR), 2.0);
    float ndv = max(dot(N, V), 0.0);
    float fresnel = f0 + (1.0 - f0) * pow(1.0 - ndv, 5.0);

    // Primary crisp softbox studio catchlight + secondary gentle fill highlight + subtle sky band
    float spec1 = pow(max(dot(R, L1), 0.0), 190.0);
    float spec1Core = pow(max(dot(R, L1), 0.0), 720.0);
    float spec2 = pow(max(dot(R, L2), 0.0), 260.0);
    float skyBand = smoothstep(0.18, 0.72, R.y) * 0.14;

    float lumGain = mix(0.45, 1.35, clamp(sceneLum, 0., 1.));
    float refl = clamp(corneaReflect, 0.0, 1.6);

    vec3 col = vec3(0.95, 0.975, 1.0) * (spec1 * 0.65 + spec1Core * 0.85)
             + vec3(0.86, 0.92, 1.0) * (spec2 * 0.24 + skyBand + fresnel * 0.42);
    float alpha = clamp((0.015 + fresnel * 0.45 + spec1 * 0.62 + spec1Core * 0.35 + spec2 * 0.20 + skyBand * 0.35) * refl * lumGain, 0.0, 0.96);
    gl_FragColor = vec4(col * refl * lumGain, alpha);
    #include <colorspace_fragment>
  }
`;

// Wet tear meniscus & pink lacrimal caruncle shader
const tearVertex = `
  varying vec3 n;
  varying vec2 uvCoord;
  void main(){
    n = normalMatrix * normal;
    uvCoord = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
  }
`;
const tearFragment = `
  varying vec3 n;
  varying vec2 uvCoord;
  uniform vec3 lightDir;
  uniform float photographic;
  uniform float corneaReflect;
  void main(){
    vec3 N = normalize(n);
    if(!gl_FrontFacing) N = -N;
    vec3 L = normalize(lightDir);
    vec3 H = normalize(L + vec3(0., 0., 1.));
    // glTF V-flipped: meniscus sits at uvCoord.y in [0.58, 0.95], caruncle at [0.08, 0.42]
    float isCaruncle = 1.0 - smoothstep(0.45, 0.58, uvCoord.y);
    float ndl = max(dot(N, L), 0.0);
    float wetSpec = pow(max(dot(N, H), 0.0), 220.0) * clamp(corneaReflect, 0.0, 1.5);
    vec3 caruncleCol = mix(vec3(0.85, 0.80, 0.76), vec3(0.56, 0.26, 0.26), photographic) * (0.38 + 0.65 * ndl);
    vec3 meniscusCol = vec3(0.96, 0.98, 1.0);
    vec3 col = mix(meniscusCol * (0.15 + 1.15 * wetSpec), caruncleCol + vec3(0.96, 0.94, 0.95) * wetSpec * 0.65, isCaruncle);
    float alpha = mix(clamp(0.04 + wetSpec * 0.68, 0.0, 0.78), 0.92, isCaruncle);
    gl_FragColor = vec4(col, alpha);
    #include <colorspace_fragment>
  }
`;

export function describe(mesh) {
  const original = mesh.material;
  const label = (mesh.name + ' ' + (original.name || '')).toLowerCase();
  const ocularAtlas = original.userData?.ocularAtlas === 'dual_polar_v1' || Boolean(original.normalMap && /eye/.test(label));
  return {
    mesh,
    original,
    label,
    cornea: /cornea|eye_exterior|clear.?lens/.test(label),
    eye: /iris|eye|sclera|pupil/.test(label) && !/eyelash|tear|meniscus/.test(label),
    ocularAtlas,
    eyelash: /eyelash/.test(label),
    tear: /tear|meniscus|caruncle/.test(label),
    oral: /tongue|mouth|gums/.test(label),
  };
}

export function prepare(item, rotation, anisotropy) {
  const { mesh, original, label, eye, oral, cornea, ocularAtlas, eyelash, tear } = item;
  const defaultLight = new T.Vector3(-0.66, 0.63, 0.69).normalize();

  if (cornea) {
    const shaderMeta = original.userData?.eyeShader || {};
    mesh.renderOrder = 3;
    item.clay = item.texture = new T.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      uniforms: {
        lightDir: { value: defaultLight.clone() },
        corneaReflect: { value: shaderMeta.reflectionStrength ?? 1.0 },
        corneaIOR: { value: shaderMeta.ior ?? 1.376 },
        sceneLum: { value: 0.5 },
      },
      vertexShader: corneaVertex,
      fragmentShader: corneaFragment,
    });
    return;
  }

  if (tear) {
    mesh.renderOrder = 2;
    const makeTear = (photo) => new T.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      side: T.DoubleSide,
      uniforms: {
        lightDir: { value: defaultLight.clone() },
        photographic: { value: photo ? 1 : 0 },
        corneaReflect: { value: 1.0 },
      },
      vertexShader: tearVertex,
      fragmentShader: tearFragment,
    });
    item.clay = makeTear(false);
    item.texture = makeTear(true);
    item.isPhoto = false;
    return;
  }

  const geom = mesh.geometry, num = geom.attributes.position.count, cols = geom.attributes.color;
  geom.setAttribute('rigHighlight', new T.BufferAttribute(new Float32Array(num), 1));
  if (!geom.attributes.ambientField) {
    const af = new Float32Array(num * 4);
    for (let i = 0; i < num; ++i) af[i * 4 + 3] = 1;
    geom.setAttribute('ambientField', new T.BufferAttribute(af, 4));
  }
  const clay = new Float32Array(num * 3), source = new Float32Array(num * 3);
  const separateEyes = /^(eyes|irises|pupils|scleras)$/i.test(original.name);
  const legacy = cols && /gnm.?head/.test(label);
  const base = original.color || new T.Color();
  for (let i = 0; i < num; ++i) {
    const r = cols ? cols.getX(i) : 1, g = cols ? cols.getY(i) : 1, b = cols ? cols.getZ(i) : 1;
    const j = i * 3;
    source[j] = r * base.r; source[j + 1] = g * base.g; source[j + 2] = b * base.b;
    if (cols && (eye || oral)) {
      for (let c = j; c < j + 3; c++) {
        const x = source[c];
        source[c] = x <= .04045 ? x / 12.92 : ((x + .055) / 1.055) ** 2.4;
      }
    }
    let tone = oral ? .31 : eyelash ? .14 : 1;
    if (label.includes('pupil')) tone = .033;
    else if (label.includes('iris') && (separateEyes || !original.map)) tone = .20;
    else if (label.includes('inner eye')) tone = .27;
    else if ((legacy || eye) && cols) {
      if (r < .19) tone = .038;
      else if (r < .56 && g < .39) tone = .20;
      else if (r > .91) tone = 1.085;
    }
    clay[j] = clay[j + 1] = clay[j + 2] = tone;
  }

  const map = original.map;
  if (map) map.anisotropy = anisotropy;
  const nMap = original.normalMap || null;
  if (nMap) nMap.anisotropy = anisotropy;

  if (eyelash) mesh.renderOrder = 1;

  const textureEyes = eye && map && !separateEyes && !label.includes('inner eye');
  const make = (texture) => {
    const usePhoto = texture || textureEyes;
    if (ocularAtlas) {
      return new T.ShaderMaterial({
        uniforms: {
          worldToView: { value: rotation },
          photographic: { value: usePhoto ? 1 : 0 },
          shadowRelief: { value: 0 },
          photo: { value: usePhoto && map ? map : null },
          eyeNormalMap: { value: nMap },
          hasNormalMap: { value: nMap ? 1 : 0 },
          stone: { value: new T.Color(0xf7ede0) },
          lightDir: { value: defaultLight.clone() },
          sceneLum: { value: 0.5 },
          pupilRatioL: { value: 1.0 },
          pupilRatioR: { value: 1.0 },
          corneaRefract: { value: 1.0 },
          corneaIOR: { value: 1.376 },
        },
        defines: usePhoto && map ? { WITH_TEXTURE: 1 } : {},
        side: T.DoubleSide,
        vertexShader: vertex,
        fragmentShader: ocularEyeFragment,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
      });
    }
    return new T.ShaderMaterial({
      uniforms: {
        worldToView: { value: rotation },
        photographic: { value: usePhoto ? 1 : 0 },
        shadowRelief: { value: 0 },
        photo: { value: usePhoto && map ? map : null },
        eye: { value: eye ? .45 : 0 },
        stone: { value: new T.Color(0xf7ede0) },
        lightDir: { value: defaultLight.clone() },
        sceneLum: { value: 0.5 },
      },
      defines: usePhoto && map ? { WITH_TEXTURE: 1 } : {},
      side: T.DoubleSide,
      vertexShader: vertex,
      fragmentShader: fragment,
      polygonOffset: true,
      polygonOffsetFactor: 1,
      polygonOffsetUnits: 1,
    });
  };
  item.clay = make(false);
  item.texture = make(true);
  item.clayColor = textureEyes ? source : clay;
  item.sourceColor = source;
  geom.setAttribute('pigment', new T.BufferAttribute(item.clayColor.slice(), 3));
  item.isPhoto = false;
}

export function display(item, mode) {
  const { mesh, cornea, tear } = item;
  mesh.material = mode === 'texture' ? item.texture : item.clay;
  mesh.visible = !((cornea || tear) && mode === 'wire');
  if (cornea || tear) return;
  if (item.isPhoto !== (mode === 'texture')) {
    item.isPhoto = mode === 'texture';
    const buffer = mesh.geometry.attributes.pigment;
    buffer.array.set(item.isPhoto ? item.sourceColor : item.clayColor);
    buffer.needsUpdate = true;
  }
  if (mode === 'wire' && !item.wire) {
    const ink = new T.MeshBasicMaterial({
      color: 0x263438,
      wireframe: true,
      transparent: true,
      opacity: .67,
      depthWrite: false,
      side: T.FrontSide,
    });
    item.wire = new T.Mesh(mesh.geometry, ink);
    mesh.add(item.wire);
  }
  if (item.wire) item.wire.visible = mode === 'wire';
}
