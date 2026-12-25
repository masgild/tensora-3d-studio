# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Adapted from google/GNM fit_gnm_to_image.py.

TENSORA 3D Studio modification: read local checkpoints only, run the single-image
fitter, and retain only geometry and fit statistics for texture export.
"""
import hashlib
import json

import numpy as np

from runtime import GLR, GMR, HEAD
from gnm.prediction import gnm_loader
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import first_order_fitter
from gnm.prediction.fitter import forward
from gnm.prediction.fitter import parameters as parameters_module
from gnm.prediction.fitter import sample_data_loader
from gnm.prediction.fitter.losses import face_losses
from gnm.prediction.fitter.processors import box as box_processor
from gnm.prediction.fitter.processors import gmr as gmr_processor
from gnm.prediction.fitter.processors import intrinsics
from gnm.prediction.fitter.processors import landmark_weights
from gnm.prediction.fitter.processors import landmarks as landmarks_processor
from gnm.prediction.fitter.processors import pipeline as pipeline_module
from gnm.prediction.fitter.processors import pnp_initializer
from gnm.prediction.fitter.scenarios import collection_builder
from gnm.prediction.fitter.scenarios import presets
from gnm.prediction.fitter.scenarios import scenario
from gnm.prediction.predictors import gmr
from gnm.prediction.predictors import landmarks
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.shape import gnm_jax
from gnm.shape import gnm_numpy


def fit(image_path, dest, log):
    sample = sample_data_loader.load_sample(str(image_path))
    if sample.scenario != scenario.Scenario.SINGLE_PERSON_IMAGE:
        raise ValueError("Expected one portrait image")
    height, width = sample.images.shape[:2]
    landmark_model = landmarks.LandmarkModel.from_custom_dir(
        str(GLR / "vit_large"), accelerator="cpu"
    )
    gmr_model = gmr.GMRModel.from_custom_dir(
        str(GMR), signature="inference_with_camera_to_image", accelerator="cpu"
    )
    gnm_np = gnm_numpy.GNM.from_custom_file(str(HEAD))
    gnm_loader.register_fitter_vertex_groups(gnm_np)
    gnm_jnp = gnm_jax.GNM.from_gnm(gnm_np)

    detector = iterative_detector.IterativeDetector(model=landmark_model)
    builder = collection_builder.CollectionBuilder.from_scenario(
        scenario.Scenario.SINGLE_PERSON_IMAGE,
        gnm_np=gnm_np,
        image_processor=sample.image_processor,
    )
    fitter = first_order_fitter.FirstOrderFitter(
        stages=presets.single_image_preset(),
        forward_fn=lambda parameters, collection: (
            forward.landmark_fitting_forward(
                gnm_jnp=gnm_jnp,
                parameters=parameters,
                collection=collection,
            )
        ),
        losses=face_losses.build_face_loss(gnm_np=gnm_np),
        verbose=False,
    )
    pipeline = pipeline_module.ProcessorPipeline(
        processors=(
            # builder.processors[0] loads the input image first.
            builder.processors[0],
            box_processor.IndependentImageBoxProcessor(detector=detector),
            landmarks_processor.DenseLandmarksProcessor(
                model=landmark_model, refinement_steps=0
            ),
            # *builder.processors[1:] seeds default GNM and camera parameters.
            *builder.processors[1:],
            landmark_weights.OutOfFrameWeightsProcessor(),
            intrinsics.IntrinsicsFromImageSizeProcessor(focal_scale=3.5),
            gmr_processor.GMRProcessor(model=gmr_model, gnm_np=gnm_np),
            pnp_initializer.GNMPnPInitializer(gnm_np=gnm_np),
            fitter,
        )
    )

    obs = collection_module.Collection()
    params = parameters_module.FittingParameters()
    for proc in pipeline:
        log("Running", type(proc).__name__)
        obs, params = proc.process(obs, params)
        if isinstance(proc, landmarks_processor.DenseLandmarksProcessor):
            points = np.asarray(obs.landmarks.points).reshape(-1, 2)
            if points.shape != (729, 2) or not np.isfinite(points).all():
                raise ValueError("Invalid GNM landmarks")
        if isinstance(proc, pnp_initializer.GNMPnPInitializer):
            initial = forward.landmark_fitting_forward(params, obs, gnm_jnp=gnm_jnp)
            pre = np.asarray(initial.landmarks_2d).reshape(-1, 2)

    log("Solved")
    mesh = forward.landmark_fitting_forward(params, obs, gnm_jnp=gnm_jnp)
    proj = np.asarray(mesh.landmarks_2d).reshape(-1, 2)
    vert2d = np.asarray(mesh.camera.project(mesh.vertices)).reshape(-1, 2)
    g = params.gnm
    poses = np.asarray(g.rotations.value).squeeze().copy()
    poses[:2] = 0
    verts = np.asarray(gnm_np(
        identity=np.asarray(g.identity.value).squeeze()[None],
        expression=np.asarray(g.expression.value).squeeze()[None],
        rotations=poses[None],
        translation=np.zeros((1, 3), np.float32),
    )).reshape(-1, 3)
    faces = np.asarray(gnm_np.triangles, dtype="int32")
    if len(verts) != gnm_np.num_vertices or not all(
        np.isfinite(arr).all() for arr in (verts, proj, pre, vert2d)
    ):
        raise ValueError("Invalid GNM geometry")
    np.savez_compressed(
        dest / "geometry.npz", vertices=verts, faces=faces, landmarks=points,
        projected=proj, initial=pre, vertices2d=vert2d,
        world=np.asarray(mesh.vertices).reshape(-1, 3),
        worldLandmarks=np.asarray(mesh.landmarks_3d).reshape(-1, 3),
    )
    err = np.linalg.norm(points - proj, axis=1)
    summary = dict(
        input_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
        width=width, height=height,
        model="GNM v4.0 GLR ViT-Large, GMR ViT-Large, JAX single image preset",
        landmarks=len(points), vertices=len(verts), triangles=len(faces),
        before_median_px=float(np.median(np.linalg.norm(pre - points, axis=1))),
        median_px=float(np.median(err)), p90_px=float(np.percentile(err, 90)),
        max_px=float(err.max()), unit="metres (estimated)",
    )
    (dest / "fit.json").write_text(json.dumps(summary, allow_nan=False), encoding="utf-8")
