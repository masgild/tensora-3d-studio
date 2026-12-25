// Tensora Studio Eye Refinement UI controller (non-destructive, persisted per job).
const $ = id => document.getElementById(id);

export function eyeDesk({ req, viewport, safe, toast, currentItem, reloadModel, openRigForEye, onPanelChange }) {
  let active = false;
  let working = false;
  let comparingBefore = false;
  let eyeStateCache = null;
  let saveTimer = 0;

  const toggle = $('eyeToggle');
  const pane = $('eyePane');

  function setPanel(open) {
    active = open;
    pane.hidden = !open;
    toggle.setAttribute('aria-pressed', String(open));
    if (open) {
      $('meshTab').setAttribute('aria-pressed', 'false');
      $('rigToggle').setAttribute('aria-pressed', 'false');
      $('rigPane').hidden = true;
      document.querySelector('aside').classList.add('editing');
    } else if ($('rigPane').hidden) {
      document.querySelector('aside').classList.remove('editing');
      $('meshTab').setAttribute('aria-pressed', 'true');
    }
    onPanelChange?.(open);
  }

  function readConfigFromUI() {
    return {
      enabled: true,
      pupil_left_mm: +$('eyePupilL').value,
      pupil_right_mm: +$('eyePupilR').value,
      auto_pupil: $('eyeAutoPupil').checked,
      scene_illumination: +$('eyeIllum').value / 100,
      iris_detail: +$('eyeIrisDetail').value / 100,
      iris_hue_shift: +$('eyeIrisHue').value,
      iris_saturation: +$('eyeIrisSat').value / 100,
      cornea_reflection: +$('eyeCorneaRefl').value / 100,
      cornea_refraction: +$('eyeCorneaRefr').value / 100,
      cornea_ior: 1.376,
      sclera_vascular: +$('eyeScleraVasc').value / 100,
      sclera_redness: +$('eyeScleraRed').value / 100,
      eyelid_contact: +$('eyeLidContact').value / 100,
      gaze_eyelid_follow: $('eyeGazeFollow').checked,
      texture_cleanup: +$('eyeTexCleanup').value / 100,
      include_eyelashes: $('eyeLashes').checked,
      include_tear_meniscus: $('eyeMeniscus').checked,
    };
  }

  function updateOutputs() {
    $('eyePupilLOut').textContent = (+$('eyePupilL').value).toFixed(1) + ' mm';
    $('eyePupilROut').textContent = (+$('eyePupilR').value).toFixed(1) + ' mm';
    $('eyeIllumOut').textContent = $('eyeIllum').value + '%';
    $('eyeIrisDetailOut').textContent = $('eyeIrisDetail').value + '%';
    $('eyeIrisHueOut').textContent = $('eyeIrisHue').value + '°';
    $('eyeIrisSatOut').textContent = $('eyeIrisSat').value + '%';
    $('eyeCorneaReflOut').textContent = $('eyeCorneaRefl').value + '%';
    $('eyeCorneaRefrOut').textContent = $('eyeCorneaRefr').value + '%';
    $('eyeLightAzOut').textContent = $('eyeLightAz').value + '°';
    $('eyeScleraVascOut').textContent = $('eyeScleraVasc').value + '%';
    $('eyeScleraRedOut').textContent = $('eyeScleraRed').value + '%';
    $('eyeGazeYawOut').textContent = $('eyeGazeYaw').value + '°';
    $('eyeGazePitchOut').textContent = $('eyeGazePitch').value + '°';
    $('eyeFocusDistOut').textContent = (+$('eyeFocusDist').value).toFixed(2) + ' m';
    $('eyeBlinkOut').textContent = $('eyeBlink').value + '%';
    $('eyeBlinkLOut').textContent = $('eyeBlinkL').value + '%';
    $('eyeBlinkROut').textContent = $('eyeBlinkR').value + '%';
    $('eyeSquintOut').textContent = $('eyeSquint').value + '%';
    $('eyeLidContactOut').textContent = $('eyeLidContact').value + '%';
    $('eyeTexCleanupOut').textContent = $('eyeTexCleanup').value + '%';
  }

  function pushLiveViewer() {
    const view = viewport();
    if (!view?.setEyeState) return;
    view.setEyeState({
      autoPupil: $('eyeAutoPupil').checked,
      pupilLeftMm: +$('eyePupilL').value,
      pupilRightMm: +$('eyePupilR').value,
      illumination: +$('eyeIllum').value / 100,
      corneaReflect: +$('eyeCorneaRefl').value / 100,
      corneaRefract: +$('eyeCorneaRefr').value / 100,
      lightAzimuthDeg: +$('eyeLightAz').value,
      gazeYawDeg: +$('eyeGazeYaw').value,
      gazePitchDeg: +$('eyeGazePitch').value,
      focusDistance: +$('eyeFocusDist').value,
      binocularFixation: $('eyeBinocular').checked,
      liveSaccades: $('eyeLiveSaccades').checked,
      gazeLidFollow: $('eyeGazeFollow').checked,
      autoBlink: $('eyeAutoBlink').checked,
      blinkLeft: +$('eyeBlinkL').value / 100,
      blinkRight: +$('eyeBlinkR').value / 100,
      squint: +$('eyeSquint').value / 100,
      liveAnim: Math.abs(+$('eyeGazeYaw').value) > 0.1 || Math.abs(+$('eyeGazePitch').value) > 0.1 || +$('eyeFocusDist').value < 2.4 || $('eyeLiveSaccades').checked || $('eyeAutoBlink').checked || +$('eyeBlinkL').value > 0 || +$('eyeBlinkR').value > 0 || +$('eyeSquint').value > 0,
    });
  }

  function scheduleSaveConfig() {
    clearTimeout(saveTimer);
    const rec = currentItem();
    if (!rec || rec.mode !== 'face' || !/^[a-f0-9]{32}$/.test(rec.id)) return;
    saveTimer = setTimeout(() => {
      req('eye/' + rec.id + '/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(readConfigFromUI()),
      }).catch(() => {});
    }, 350);
  }

  function updateCustomTextureUI(hasCustom, recId, info) {
    const badge = $('eyeTexBadge');
    const preview = $('eyeTexPreview');
    const link = $('eyeTexPreviewLink');
    const clearBtn = $('eyeTexClearBtn');
    const hint = $('eyeTexHint');
    if (!badge || !preview) return;
    if (hasCustom && recId) {
      const url = '/api/eye/' + recId + '/texture?t=' + Date.now();
      badge.textContent = 'Custom';
      badge.classList.add('custom');
      preview.src = url;
      link.href = url;
      clearBtn.hidden = false;
      hint.textContent = info
        ? `Custom texture active (${info.source_size?.[0] || '?'}×${info.source_size?.[1] || '?'} · ${info.layout === 'dual_eye' ? '2:1 dual-eye' : '1:1 mirrored'}).`
        : 'Custom eye texture uploaded. Click Apply Eye Refinement (or Re-Apply) to bake onto the character.';
    } else {
      badge.textContent = 'Procedural';
      badge.classList.remove('custom');
      preview.src = '/static/files/sample-eye-uv-guide.png';
      link.href = '/static/files/sample-eye-uv-guide.png';
      clearBtn.hidden = true;
      hint.textContent = 'Upload a 2:1 dual-eye polar atlas (2048×1024, L/R) or 1:1 single-eye texture (1024×1024, PNG/JPG/WebP).';
    }
  }

  function hydrateUI(cfg, report, hasBefore, hasCustomTexture = false) {
    if (cfg) {
      if (cfg.pupil_left_mm != null) $('eyePupilL').value = String(cfg.pupil_left_mm);
      if (cfg.pupil_right_mm != null) $('eyePupilR').value = String(cfg.pupil_right_mm);
      $('eyeAutoPupil').checked = Boolean(cfg.auto_pupil);
      if (cfg.scene_illumination != null) $('eyeIllum').value = String(Math.round(cfg.scene_illumination * 100));
      if (cfg.iris_detail != null) $('eyeIrisDetail').value = String(Math.round(cfg.iris_detail * 100));
      if (cfg.iris_hue_shift != null) $('eyeIrisHue').value = String(Math.round(cfg.iris_hue_shift));
      if (cfg.iris_saturation != null) $('eyeIrisSat').value = String(Math.round(cfg.iris_saturation * 100));
      if (cfg.cornea_reflection != null) $('eyeCorneaRefl').value = String(Math.round(cfg.cornea_reflection * 100));
      if (cfg.cornea_refraction != null) $('eyeCorneaRefr').value = String(Math.round(cfg.cornea_refraction * 100));
      if (cfg.sclera_vascular != null) $('eyeScleraVasc').value = String(Math.round(cfg.sclera_vascular * 100));
      if (cfg.sclera_redness != null) $('eyeScleraRed').value = String(Math.round(cfg.sclera_redness * 100));
      if (cfg.eyelid_contact != null) $('eyeLidContact').value = String(Math.round(cfg.eyelid_contact * 100));
      if (cfg.texture_cleanup != null) $('eyeTexCleanup').value = String(Math.round(cfg.texture_cleanup * 100));
      if (cfg.include_eyelashes != null) $('eyeLashes').checked = Boolean(cfg.include_eyelashes);
      if (cfg.include_tear_meniscus != null) $('eyeMeniscus').checked = Boolean(cfg.include_tear_meniscus);
    }
    const applied = Boolean(report?.applied);
    $('eyeApply').textContent = applied ? 'Re-Apply Eye Refinement' : 'Apply Eye Refinement';
    $('eyeCompareBtn').hidden = !hasBefore;
    $('eyeRevert').hidden = !hasBefore;
    $('eyeCompareBtn').textContent = comparingBefore ? 'Show Refined Eyes' : 'Compare Before';
    if (applied && report.left) {
      $('eyeStatus').textContent = `Refined (${report.elapsed_s}s) · ${report.left.appearance.eye_hue_category} · Iris ${report.left.iris_diameter_mm} mm · Penetration ${report.geometry_metrics?.left?.penetration_after_mm ?? 0} mm`;
      const ed = report.eyelid_diagnostics?.sides?.left;
      const b100 = ed?.blink_stages?.blink_100;
      const combos = report.eyelid_diagnostics?.combinations || {};
      const maxComboPen = Math.max(0, ...Object.values(combos).map(c => c.penetration_after_mm ?? 0));
      if (ed && b100) {
        $('eyeCollisionDiag').textContent = `Blink100 Gap ${b100.aperture_gap_mm} mm · Penetration ${b100.penetration_mm} mm · Thickness ${b100.eyelid_thickness_mm} mm · Canthal Drift ${b100.canthal_drift_mm} mm · 9 Combos Max Pen ${maxComboPen} mm`;
      }
    } else {
      $('eyeStatus').textContent = 'Optional post-GNM ocular geometry, iris/sclera, pupil, lashes & cornea refinement.';
      $('eyeCollisionDiag').textContent = 'Collision diagnostics available after Eye Refinement.';
    }
    updateOutputs();
    updateCustomTextureUI(hasCustomTexture, currentItem()?.id, report?.custom_eye_texture || null);
    pushLiveViewer();
  }

  async function syncState() {
    const rec = currentItem();
    comparingBefore = false;
    if (!rec || rec.mode !== 'face' || !/^[a-f0-9]{32}$/.test(rec.id)) {
      toggle.disabled = true;
      setPanel(false);
      return;
    }
    toggle.disabled = working;
    try {
      const data = await (await req('eye/' + rec.id + '/state')).json();
      eyeStateCache = data;
      hydrateUI(data.config, data.report, data.hasBefore, Boolean(data.hasCustomTexture));
    } catch {
      hydrateUI(null, null, false, false);
    }
  }

  // Bind live controls
  const liveIds = [
    'eyePupilL', 'eyePupilR', 'eyeAutoPupil', 'eyeIllum',
    'eyeCorneaRefl', 'eyeCorneaRefr', 'eyeLightAz',
    'eyeGazeYaw', 'eyeGazePitch', 'eyeFocusDist', 'eyeBinocular', 'eyeLiveSaccades',
    'eyeGazeFollow', 'eyeAutoBlink',
  ];
  for (const id of liveIds) {
    $(id).addEventListener('input', () => {
      if (id === 'eyePupilL' && $('eyePupilLock').checked) $('eyePupilR').value = $('eyePupilL').value;
      if (id === 'eyePupilR' && $('eyePupilLock').checked) $('eyePupilL').value = $('eyePupilR').value;
      updateOutputs();
      pushLiveViewer();
      scheduleSaveConfig();
    });
  }

  // Texture / geometry bake controls update outputs & persist config for next Apply
  for (const id of ['eyeIrisDetail', 'eyeIrisHue', 'eyeIrisSat', 'eyeScleraVasc', 'eyeScleraRed', 'eyeLidContact', 'eyeTexCleanup', 'eyeLashes', 'eyeMeniscus']) {
    $(id).addEventListener('input', () => {
      updateOutputs();
      scheduleSaveConfig();
    });
  }

  // Curved Blink, Independent L/R Closure, Trigger Blink & Squint preview sliders
  async function ensureRigAndPush() {
    updateOutputs();
    await openRigForEye?.();
    pushLiveViewer();
  }
  $('eyeBlink').addEventListener('input', safe(async () => {
    $('eyeBlinkL').value = $('eyeBlink').value;
    $('eyeBlinkR').value = $('eyeBlink').value;
    await ensureRigAndPush();
  }));
  $('eyeBlinkL').addEventListener('input', safe(ensureRigAndPush));
  $('eyeBlinkR').addEventListener('input', safe(ensureRigAndPush));
  $('eyeSquint').addEventListener('input', safe(ensureRigAndPush));
  $('eyeTriggerBlink').onclick = safe(async () => {
    await openRigForEye?.();
    pushLiveViewer();
    viewport()?.triggerBlink?.($('eyeBlinkType').value);
  });

  $('eyeApply').onclick = safe(async () => {
    const rec = currentItem();
    if (!rec || working) return;
    working = true;
    $('eyeApply').disabled = true;
    $('eyeStatus').textContent = 'Refining eyeballs, iris stroma, sclera, lashes & tear meniscus…';
    try {
      const report = await (await req('eye/' + rec.id + '/refine', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(readConfigFromUI()),
      })).json();
      comparingBefore = false;
      await reloadModel(rec, 'model', true);
      hydrateUI(report.config, report, report.has_before_backup, Boolean(report.custom_eye_texture));
      toast('Eye refinement applied (' + report.elapsed_s + 's)');
    } finally {
      working = false;
      $('eyeApply').disabled = false;
    }
  });

  // Custom Eye Texture Upload & Clear (supports 2:1 dual-eye atlas or 1:1 single-eye polar texture)
  $('eyeTexUploadBtn').onclick = () => {
    if (!working) $('eyeTexFile').click();
  };
  $('eyeTexFile').addEventListener('change', safe(async (ev) => {
    const file = ev.target.files?.[0];
    ev.target.value = '';
    const rec = currentItem();
    if (!file || !rec || working) return;
    working = true;
    $('eyeApply').disabled = true;
    $('eyeTexUploadBtn').disabled = true;
    $('eyeStatus').textContent = 'Uploading custom eye texture & applying Eye Refinement…';
    try {
      const up = await (await req('eye/' + rec.id + '/texture', {
        method: 'POST',
        headers: { 'Content-Type': file.type || 'image/png' },
        body: await file.arrayBuffer(),
      })).json();
      updateCustomTextureUI(true, rec.id, { source_size: [up.width, up.height], layout: up.layout });
      const report = await (await req('eye/' + rec.id + '/refine', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(readConfigFromUI()),
      })).json();
      comparingBefore = false;
      await reloadModel(rec, 'model', true);
      hydrateUI(report.config, report, report.has_before_backup, true);
      toast(`Custom eye texture applied (${up.width}×${up.height} · ${up.layout === 'dual_eye' ? 'dual-eye' : 'single-eye mirrored'})`);
    } finally {
      working = false;
      $('eyeApply').disabled = false;
      $('eyeTexUploadBtn').disabled = false;
    }
  }));
  $('eyeTexClearBtn').onclick = safe(async () => {
    const rec = currentItem();
    if (!rec || working) return;
    working = true;
    $('eyeTexClearBtn').disabled = true;
    try {
      await req('eye/' + rec.id + '/texture/clear', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: '{}',
      });
      updateCustomTextureUI(false, rec.id, null);
      if (eyeStateCache?.applied) {
        const report = await (await req('eye/' + rec.id + '/refine', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(readConfigFromUI()),
        })).json();
        await reloadModel(rec, 'model', true);
        hydrateUI(report.config, report, report.has_before_backup, false);
      }
      toast('Cleared custom eye texture; restored procedural iris & sclera.');
    } finally {
      working = false;
      $('eyeTexClearBtn').disabled = false;
    }
  });

  $('eyeCompareBtn').onclick = safe(async () => {
    const rec = currentItem();
    if (!rec || working) return;
    comparingBefore = !comparingBefore;
    await reloadModel(rec, comparingBefore ? 'eye-before' : 'model', true);
    $('eyeCompareBtn').textContent = comparingBefore ? 'Show Refined Eyes' : 'Compare Before';
  });

  $('eyeRevert').onclick = safe(async () => {
    const rec = currentItem();
    if (!rec || working) return;
    working = true;
    try {
      await req('eye/' + rec.id + '/revert', { method: 'POST', body: '{}' , headers: { 'Content-Type': 'application/json' }});
      comparingBefore = false;
      await reloadModel(rec, 'model', true);
      await syncState();
      toast('Reverted to original pre-refinement eyes.');
    } finally {
      working = false;
    }
  });

  toggle.onclick = safe(async () => {
    if (working) return;
    if (active) {
      setPanel(false);
    } else {
      await syncState();
      setPanel(true);
    }
  });

  return {
    get active() { return active; },
    sync: syncState,
    close() { setPanel(false); },
    enable(ok) {
      const rec = currentItem();
      const canUse = ok && rec?.mode === 'face' && /^[a-f0-9]{32}$/.test(rec.id);
      toggle.disabled = !canUse || working;
      if (!canUse && active) setPanel(false);
    },
  };
}

