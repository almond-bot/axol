"""Live 3D reconstruction of the robot's surroundings from its depth cameras.

Only cameras with depth feed the scene: the head ZED X Mini and ZED X Nano
wrist cameras (stereo). Mono wrist cameras (ZED X One S) stay plain video.

Modules
───────
    types       Shared dataclasses: ``DepthFrame``, ``DepthSourceSpec``, ``PickHit``
    protocol    The "SCN1" binary voxel-chunk message and its constants
    feed        Process-level registry: joint, base-pose and depth-source samples
                published by the running operation, read by the scene worker

The fusion engine, depth cleaning and worker subprocess live in sibling modules
(``voxels``, ``fine``, ``sdk_depth``, ``posing``, ``history``, ``worker``,
``sim``). Import
the submodule you need; nothing is re-exported here so importing the package
stays cheap.
"""
