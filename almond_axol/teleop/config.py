"""VRTeleopConfig dataclass with all tunable parameters for a VRTeleop session."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from ..constants import GRIPPER_ALIASES

# Re-engage behaviour of a grip (see ``VRTeleopConfig.reengage``). Registered
# as a draccus choice in ``almond_axol.cli.config``.
ReengageMode = Literal["clutch", "ramp"]
_logger = logging.getLogger(__name__)


@dataclass
class VRTeleopConfig:
    """Configuration for a :class:`VRTeleop` session.

    Attributes:
        rest_pose_left: Left arm rest configuration in radians, shape (7,) in
            ARM_JOINTS order (no gripper). Used as the reset target.
        rest_pose_right: Right arm rest configuration in radians, shape (7,) in
            ARM_JOINTS order (no gripper). Used as the reset target.
        frequency: Control (CAN command) loop rate in Hz used by
            :meth:`VRTeleop.run` and as waypoint density for reset
            trajectories. Each cycle sends 8 impedance/position commands per
            arm bus whose replies carry all feedback — ~16 frames ≈ 2.1 ms
            of bus time — so 120 Hz runs each 1 Mbps arm bus at ~25%
            utilisation. A higher rate mainly buys the host damping loop
            phase margin (its transport delay is one cycle).
        ik_frequency: IK dispatch rate in Hz — how often VR frames are sent
            to the IK subprocess. Decoupled from ``frequency``: solves cost
            5-10 ms, so the solver can't follow the CAN rate; the control
            loop interpolates between solutions (segment playback + the
            trapezoidal output filter).
        reset_speed: Average joint velocity (rad/s) of the worst-case joint
            during a return-to-rest move. JAX smoothstep peaks at
            ``1.5 * reset_speed``; Mink's quintic timing and joint cap use
            ``1.875 * reset_speed``. Determines the
            number of trajectory waypoints based on the distance to the
            rest pose, subject to ``reset_min_duration`` below.
        reset_min_duration: Floor (seconds) on the return-to-rest trajectory
            duration. Prevents near-rest starts from snapping home in a
            handful of frames and gives every reset a consistent minimum
            feel regardless of starting pose. Defaults to ``1.5`` s.
        reset_rest_weight: JAX-only cost weight penalising deviation from the reset
            target pose during collision-aware trajectory generation.
        reset_limit_weight: JAX-only cost weight penalising joint-limit violations
            during reset trajectory generation.
        reset_collision_margin: JAX-only clearance activation margin (m)
            for the reset self-collision soft cost.
        mink_reset_collision_margin: Mink reset hard clearance (m), capped
            per pair by known home clearance minus 2 mm. Starts inside this
            buffer must recover monotonically. Defaults to 0.01 m. Shoulder
            mounts are excluded; no environment-object model is included.
        reset_collision_weight: JAX-only cost weight on self-collision penalty during
            reset trajectory generation.
        reset_max_iterations: JAX-only maximum solver iterations per reset waypoint.
        reset_torque_threshold: Contact watchdog for guarded return-to-rest
            moves (hardware only). If any arm joint's torque residual
            (measured minus modeled gravity, in the motor's torque units —
            Nm on Damiao) stays above this for a sustained window, the move
            is judged to have hit something — a gripper still hooked on the
            scene, or an operator grabbing an arm — and the arms drop into
            a limp gravity-comp hold until reset is pressed again, which
            replans from wherever the arms were left. Raise if normal
            returns false-trip on the friction / model-error background;
            ``0`` disables the watchdog. Defaults to ``4.0``.
        teleop_torque_threshold: Contact watchdog for the *tracking* phase
            (hardware only) — the same sustained-torque-residual trip as
            ``reset_torque_threshold``, but active while the operator is
            driving the arms (``axol teleop`` and ``collect-data``; replay
            playback shares this field). On a trip, tracking disengages and
            the arms drop into the limp gravity-comp hold; hand-guide them
            clear and press reset to return to rest and continue. ``0``
            (the default) disables it — tracking pushes against payloads
            and the scene on purpose, so only the return-to-rest guard is
            always on. Set a threshold (``16.0`` is the control panel's
            suggested value) to enable.
        reset_gravity_comp_kd: Velocity damping (Nm·s/rad) for the arm
            joints during the contact-fallback gravity-comp hold; same
            semantics as ``axol gravity-comp --kd``. Defaults to ``0.25``.
        hold_to_engage: Grip behaviour. ``False`` (default) is the toggle
            scheme: from rest, click both grips together to engage both
            arms; while engaged, a click on either grip toggles *that* arm
            between tracking and frozen (a frozen arm holds its pose and
            gripper — e.g. it keeps a grasp steady while the other arm
            works). ``True`` is the per-arm dead-man scheme: each arm tracks
            exactly while its own grip is held — either grip alone engages
            its arm, including from rest — and releasing a grip freezes
            that arm (pose and gripper) where it is. After a forced
            disengage (reset, dropped link, contact stop) a grip that is
            still held must be released once before it engages again.
        haptics: Quest controller vibration while an arm is engaged
            (relative mode): the rumble while an arm pushes on something
            (hardware only, see ``haptic_torque``) and, with
            ``haptic_near``, the ticks near the body. ``True`` (default)
            plays them; ``False`` silences both. The headset streams them
            as ``{"type": "haptics"}`` (see ``VRTeleopCore.haptic_levels``).
        haptic_near: Tick a controller, faster as its arm nears the IK's
            arm/base collision boundary. ``False`` (default) leaves only
            the push rumble.
        haptic_torque: Torque residual (measured minus modeled gravity, Nm
            on Damiao) at which a controller starts to rumble; the rumble
            reaches full strength at 2.5 times this. The residual is
            low-passed over ~80 ms so swings and hard stops don't buzz.
            ``0`` turns the force cue off and keeps the proximity ticks.
            Defaults to ``6.0`` (the return-to-rest contact stop).
        haptic_held_load: Keep what a gripper holds out of the rumble.
            ``True`` (default): while a gripper is closed, or box mode
            clamps a box, its arm's torque residual is fit as a held weight,
            so carrying a heavy object or box stays quiet while pushing on
            something still rumbles. In box mode the fit also models the
            squeeze but leaves it in the rumble, so closing the grip width
            onto a box rumbles once the clamp passes ``haptic_torque`` on a
            joint. Box mode's capped joints (``box_wrist_torque``,
            ``box_squeeze_torque``) start at 80% of their cap and are full
            at it. Works with any gripper; opening it forgets the load. See
            :mod:`almond_axol.teleop.held_load`.
        park_to_zero: Shutdown park. ``True`` (default): when a hardware
            session stops (**Stop** in the control panel, ``Ctrl+C``), the
            arms return to rest and then continue to the all-zero joint
            pose — hanging straight down — holding their grasp, before the
            motors are released, so nothing drops when the torque comes
            off. ``False`` stops the park at the rest pose. Both legs are
            the guarded, collision-aware return described above.
        start_motors: ``True`` (default): the session turns the arm motors
            on as it starts and moves the arms to rest. ``False`` (the
            service's always-on Teleop): it starts with the arm motors off,
            reading the arms where they hang, with the IK solver, the
            cameras and the 3D scene running; the Teleop page's **Motors**
            switch turns them on (and moves the arms to rest) and off
            (after moving them to rest) without ending the session. Motors
            found already holding are taken over as on. Hardware only: the
            simulator always starts with its motors on.
        reengage: What happens to an arm's controller↔arm mapping when its
            grip re-engages (after a freeze, a disengage, or a pause in which
            the operator walked away or the arm was moved by hand).
            ``"clutch"`` (default) re-snaps: the arm stays where it is and
            the controller's *current* pose becomes the new origin — the
            operator brings the controller to (roughly) match the arm before
            gripping, and nothing moves at the grip. ``"ramp"`` keeps
            the mapping from the arm's previous engage as a session anchor and
            eases the arm out to where that mapping says the controller now
            is — the arm comes to the hand, over ``reengage_ramp_min_s`` or
            longer (paced by ``reengage_ramp_speed``), then tracks 1:1. The
            anchor is dropped by a reset / return-to-rest (the next grip
            snaps fresh in either mode). Engages *within* box mode ignore
            it (they already blend the pair into the parallel grasp), but
            leaving box mode in ``"ramp"`` blends both arms back out to the
            mapping from before box mode.
            Toggled live from the headset HUD (``VRFrame.reengage``); this is
            the mode a session starts in.
        reengage_ramp_speed: Linear speed (m/s) that paces the ``"ramp"``
            re-engage blend: an arm 30 cm from its target takes at least
            ``0.30 / reengage_ramp_speed`` seconds to get there.
        reengage_ramp_min_s: Floor (s) on the ``"ramp"`` blend duration so a
            small correction is still eased rather than stepped.
        box_mode: Start the session in **box mode** (bimanual carry). The two
            grippers are held as a parallel pair clamping the box between
            their sides — fingers pointing forward like two flat hands, the
            flat outer face of each closed gripper against the box, held by
            friction — and *one* controller moves both arms as a pair:
            either grip engages both arms with that hand as the leader (no
            both-grips gate; the other grip switches leader), while each
            trigger still drives its own gripper. The hand's **position**
            and its full **rotation** are tracked: yaw, pitch and roll of
            the hand turn the pair about its centre, the way they turn a
            single gripper in normal teleop, so the pair can be lined up
            with a box on the table or tip a held one. On engage the
            grippers first blend into the level, fingers-forward
            configuration over ``box_align_duration`` (from wherever they
            were, e.g. after someone hand-guided the arms), then follow the
            leader controller.
            The thumbsticks keep driving Jelly's wheels and lift with their
            ordinary mapping throughout box mode, led or frozen; box mode
            takes only the one axis Jelly leaves free, the right stick's
            forward/back, for the gripper separation (forward = wider), and
            splits the stick clicks by how long they're held: a quick tap of
            either stick switches the grasp (``box_grasp``) while a grip
            leads, a hold past ~0.3 s runs the lift. The elbows
            (``box_elbow_out``) are set from the settings. The mode is a live setting
            (``VRTeleopCore.set_box_mode``, the headset's **Box** button,
            both thumbstick clicks together, the control panel); this is the
            default it starts in. Switching engages at once, no grip
            needed: into box mode the pair is led by ``box_lead_hand``
            straight away (the grippers blend into the pair first, as on
            any box engage), and out of it both arms engage together, so
            in ``"ramp"`` re-engage they blend back out to the controllers.
            A return-to-rest that leaves box mode does not engage.
        box_lead_hand: Which controller leads the pair when box mode is
            switched on, ``"right"`` (the default) or ``"left"``. The lead
            can still be handed over with the other grip, and a session
            that engages from a frozen pair is led by the grip that does.
            Live-adjustable.
        gripper: Which gripper is fitted. ``None`` (the default) follows
            the robot's
            :attr:`AxolConfig.gripper <almond_axol.robot.config.AxolConfig>`
            (``--axol.gripper``), which the CLIs and :class:`VRTeleop` adopt
            through :func:`adopt_robot_gripper`, so set it there; a value
            here that disagrees with the robot's is overridden with a
            warning. Box mode exists only with the parcel gripper
            (``"parcel_v1"`` or ``"parcel_v2"``; ``"parcel"`` is read as
            ``"parcel_v1"``): with ``"parallel"`` (the stock two-finger gripper, and
            what ``None`` means with no robot to follow) every
            box-mode setting is hidden from the headset and the control
            panel, ``box_mode`` is forced off and :meth:`VRTeleopCore.set_box_mode`
            refuses to switch it on. The parcel gripper has a fixed blade
            across the mount axis from the box and a hinged plate that folds
            back along the wrist on the box side at its open stop; box mode
            places its contact geometry
            (:class:`~almond_axol.teleop.box.ToolGeometry`): the straight
            grasp holds the box on the fixed blades' front faces, the box in
            front of the gripper bodies (so it holds nothing narrower than
            the open plates allow, ~13 cm), the angled grasp turns each
            gripper ``box_flush_deg`` inward about the plate's front edge
            onto its chamfer facet, which then touches together with the
            fixed blade's tip. The width is measured between the contact
            faces in both.
        box_flush_deg: Parcel gripper only: how far (degrees) box mode's
            angled (``"flush"``) grasp turns each gripper inward from the
            parallel grasp, about the folded plate's front edge. The
            plate's chamfer is 39.2°, so 39° lays the facet and the fixed
            blade's tip on the box together. The plate stays at its open
            stop in this grasp as everywhere else. Live-adjustable.
        box_grasp: Which of box mode's two grasps a session starts in.
            ``"straight"`` (the default): fingers straight forward (yaw 0),
            the tool's flat face on the box — the parcel gripper's fixed
            blade fronts, the box ahead of the gripper bodies; the stock
            gripper's closed fingers (width between the mounts).
            ``"flush"``: for the parcel gripper, each gripper
            turned ``box_flush_deg`` (39°) inward about the plate's front
            edge, the plate still at its stop and the width still measured
            between the contact faces. Toggled live while a grip is
            leading by a quick tap of either thumbstick (released within
            ~0.3 s; a longer hold runs the lift, and the both-sticks
            box-mode gesture never counts) or from the settings; the pair blends into the new grasp over
            ``box_align_duration``, the box kept where it is and each
            gripper moved onto the new grasp's contacts, so a box already
            held stays held. The tilt trim applies on top of
            either.
        box_face_left / box_face_right: Which flat side of each gripper
            (the mount's ``"+x"`` or ``"-x"``) is turned toward the box.
            ``"auto"`` picks whichever needs the smaller wrist turn at the
            engage — a coin toss for the parcel gripper, whose hinged blade
            is on one particular side. If a gripper engages with its fixed
            blade toward the box (the blade folds away from it) or its
            motor cap downward, pin that arm to the other side.
            Live-adjustable.
        box_grip_tilt: Fixed inward yaw trim (degrees) of each gripper in
            box mode, on top of the grasp's yaw (``straight`` 0°, ``flush``
            the tool's flush tilt). ``0`` holds the tool's contact face
            parallel to the box side. Positive turns the fingertips
            toward the box centre, negative splays them outward; the gripper
            pivots about its contact face, so the trim doesn't move the
            point of contact. A calibration constant, not a live control.
        box_width_speed: Rate (m/s) the grip width changes at full
            deflection of the right stick's forward/back in box mode.
        box_width_min: Smallest grip width (m, between the two grippers'
            contact faces) the box-mode stick allows. ``0`` (the default)
            lets the faces close all the way together; the fitted tool
            raises it, per grasp, to where the two grippers' bodies would
            meet (``ToolGeometry.min_width`` — the parcel gripper's faces
            meet first, so it adds nothing). Clamping a box means jogging
            the width *past* its size, so this sits under the thinnest
            parcel.
        box_width_max: Largest grip width (m) the box-mode sticks allow.
        box_align_duration: Seconds over which a box-mode engage blends the
            grippers from their current poses into the parallel
            configuration before the leader controller takes over 1:1.
        box_elbow_out: How far out the elbows are held in box mode, in
            degrees from down toward each arm's outboard side (``0`` hangs
            the elbows down and a little back, ``90`` holds them out level). ``0`` (the default) keeps them tucked
            beside the body: with the box pulled in to the chest the elbows
            go down and back instead of flaring out sideways. The parallel, fingers-forward gripper
            poses of box mode leave each arm's elbow swivel free; an IK
            elbow hint steers it to this angle (at ``box_elbow_weight``).
            Live-adjustable from the settings panel and the headset menu
            (**Elbows out**).
        box_stow_height: Box mode's stow (**A**, led or frozen): how far
            below the shoulders (m) the stowed box's centre is held. The
            stow squares the box level and facing forward, centres it
            between the shoulders at this height and as close in front as
            the arms reach, with the two arms mirror images of each other
            and the elbows tucked toward the base, then freezes the pair for
            driving (``IKWorker._start_stow``). The height is measured from
            the shoulders, so it moves with Jelly's lift. With the lift low
            enough that the elbows would hit Jelly's deck there, the box is
            stowed at shoulder height instead.
        box_stow_reach: Closest the stow brings the box centre to the
            shoulders' plane (m, forward of it); the plan moves it out until
            the arms reach.
        box_stow_speed: How fast (m/s) the stow moves the box.
        box_elbow_weight: IK weight on that elbow hint (compare the
            grippers' pose weights, which box mode raises to twice
            ``KinematicsConfig.pos_weight`` and four times ``ori_weight``).
            The hint only steps each elbow along the arm's own swivel, so
            it doesn't pull a gripper off its target. ``10`` (the default)
            follows the angle. ``0`` disables the hint — the
            swivel is then left alone: rest damping holds it and the
            arm/torso collision model (``KinematicsConfig.self_collision``)
            keeps it off the base — and ``box_elbow_out`` does nothing.
            Set at launch (CLI or control panel); not a live setting.
        box_wrist_torque: Cap (Nm) on the impedance spring torque of
            ``wrist_2`` and ``wrist_3`` on each arm while box mode is on and
            the arms are not on a return-to-rest (``BOX_WRIST_JOINTS`` in
            :mod:`almond_axol.teleop.core`, applied through
            ``set_spring_caps``; plain teleop runs the wrists uncapped). The
            wrists carry the clamp's moment at the tool, and the small wrist
            motors overheat pressing with ``kp`` times however far the width
            is jogged past the box: ``5`` (the default) is ~2.2° of position
            error at ``kp`` 130, enough authority to hold a clamped box.
            It doesn't stop the width closing: jogged past where the wrists
            saturate, the targets keep running in and the clamp keeps
            rising through the arm's other joints. ``0`` disables.
            Realtime-core hardware only; not a live setting.
        box_squeeze_torque: Cap (Nm) on the impedance spring torque of the
            joints that squeeze the box — ``shoulder_2`` and ``shoulder_3``
            on each arm (see ``BOX_SQUEEZE_JOINTS`` in
            :mod:`almond_axol.teleop.core`), which carry almost all of a
            lateral force at the gripper and almost none of a held box's
            weight — whenever box mode is on and the arms are not on a
            return-to-rest. Closing the grip width onto a box drives the IK
            targets *into* it; without a cap the arms then press with
            ``kp`` times the run-ahead (~6 N per centimetre of width past
            contact, and rising). With it, each command is first backed off
            toward the measured pose — the whole arm by one factor, so it
            keeps its shape and the contact face its orientation
            (``AxolArm._back_off_to_spring_caps``) — until the capped
            joints' spring is within the cap, and the realtime core then
            also keeps each capped joint's commanded position within
            ``cap / kp`` of its measured one, so the pair leans on the box
            with a bounded squeeze however far the width is jogged in and
            the face stays flat on it. Rough clamp force
            per side: the cap divided by the shoulder's lever to the
            gripper — ~0.65 m with the arms down, ~0.3 m with the box
            raised — so ``6`` Nm is roughly 9–20 N a side; the arms give
            way rather than push harder. Gravity feedforward is outside it,
            and the wrists keep ``box_wrist_torque``.
            ``0`` (the default) disables. Live-adjustable (headset menu /
            control panel); realtime-core hardware only. This is an
            opt-in hard, per-joint backstop, off by default because it
            cannot tell a squeeze from a move: the shoulders' spring
            torque during an ordinary carry — servo lag under motion, a
            few degrees at ``kp`` 250 — exceeds any cap tight enough to
            matter, so with it on the arm moving toward the other trails
            the move and the pair skews. The squeeze *force* the operator
            feels is bounded by ``box_squeeze_force`` below instead, which
            caps the clamp consistently across poses (the shoulder's lever
            to the gripper halves as the box is raised, so a fixed torque
            alone would let the force double) by holding the targets'
            depth, not by rewriting commands.
        box_squeeze_lean: Scale on box mode's **squeeze lean** (``1`` = the
            arm model's value, ``0`` = off). Jogging the width in past the
            box runs the IK targets ahead of where the box holds the
            grippers, and the arms' impedance springs turn that run-ahead
            into the clamp — ``kp`` times it, ~6 N per centimetre. A plain
            lateral run-ahead, though, is a force at the gripper *mount*
            plus the moment it takes to hold the mount's orientation fixed
            against the arm's stiffness coupling (~1.5 Nm per centimetre at
            a box-carrying pose). The tool doesn't touch the box at the
            mount: in the angled grasp the parcel gripper presses with its
            plate's chamfer facet and the fixed blade's tip 7 cm further
            along the box side, and that moment can only be carried by those
            contacts loading unevenly — the facet digs in as the tip lifts, the pinch
            the operator sees. The lean turns the run-ahead into a pure
            force through the contacts' centroid, which they then share
            evenly: from each arm's Jacobian at the commanded pose and its
            joint stiffness (:func:`almond_axol.teleop.box.squeeze_lean`),
            the gripper target is yawed inward about 1.3° per centimetre of
            clamp depth, rolled a fraction so the tall face stays flat, and
            shifted a millimetre to match, all in proportion to the depth —
            how far the targets sit past the measured mounts along the
            pair's inward normals, averaged over both arms so a carry's
            servo lag adds nothing, low-passed 0.2 s. It is an offset to
            the *target*: the arms stay position controlled, the command
            path is untouched, and neither arm is held back from a move
            (the measured-pose command shaping this replaces did exactly
            that and cost the pair its alignment). Tune by eye: raise it if
            the tip still lifts as you squeeze, lower it if the face by the
            wrist lifts instead. Live-adjustable; realtime-core hardware
            only (the sim has no compliance and reports no measurement).
        box_squeeze_trim: Bound (degrees) on box mode's **squeeze trim**;
            ``0`` turns it off. The lean above is open loop, and the arm is
            not quite its model: gear backlash, the wrist's own give and
            the gripper flexing under load all let the tip swing off the
            box further than the joint springs say, so a heavy box — more
            depth, for the friction to carry it — still shows the pinch.
            The trim closes that gap from what the encoders do see: the
            yaw between each gripper's measured mount rotation and its
            parallel slot, signed tip-out — per arm, since the two give
            differently (the grippers are identical parts, not mirrored,
            so a clamp loads their hinges opposite ways). While the
            grippers press, each arm's toe-out is integrated — 1° adds
            1°/s — into an extra inward yaw of its own target, never more
            than this many degrees, and it bleeds away (1 s) once they
            don't. A turn of the pair lags both arms the same way about up
            (toe-out on one side, toe-in on the other), so the trims only
            integrate once the pair's commanded motion has been still for
            0.3 s. They settle where each measured face is parallel to the
            box, tip and root both on it, whatever the unmodelled give
            was, about a second after the clamp. Shown as ``trim`` (mean)
            and ``trims`` (``[left, right]``) in the pair status, and
            logged once a second while pressing with each arm's depth,
            force and toe-out. Live-adjustable; realtime-core hardware only.
        box_squeeze_force: Clamp force cap (N) per arm in box mode; ``0``
            (the default) for none. The squeeze lean above knows the clamp
            force the depth produces (the arm model's stiffness along the
            lean, ~6 N per centimetre); past the cap the targets are pulled
            back out along the pair's inward normals to the cap's depth, by
            the same amount on both arms, so the pair presses with the cap
            however far the width is jogged in — at any pose, unlike a
            joint torque cap. It follows the measured width, low-passed,
            and only ever moves the two targets toward each other's
            gripper by equal amounts, so the pair stays a pair. ``8`` N a
            side holds a light parcel with margin; raise it if boxes slip,
            lower it to be gentler. Live-adjustable; realtime-core hardware
            only. ``0`` (the default) holds nothing back: the clamp keeps
            tightening as far as the width is jogged in. Past ~39 N of even
            clamp ``wrist_2`` saturates at ``box_wrist_torque`` (5 Nm) and
            further squeeze loads the facet more than the tip.
        engage_max_vel: Starting joint-velocity cap (rad/s) for the
            trapezoidal filter when teleop is first engaged after a rest-pose
            trajectory (startup or reset). Softens the transition from rest
            pose to the first IK target: the cap smoothsteps from this value
            up to ``teleop_max_vel`` over ``engage_duration`` seconds, so the
            arm starts gentle and opens up progressively (a hard restore used
            to release the error accumulated during the slow phase all at
            once). Defaults to ``reset_speed`` for a consistent feel.
        engage_duration: Seconds over which the velocity cap ramps from
            ``engage_max_vel`` to ``teleop_max_vel`` after the post-rest
            engage rising edge.
        teleop_max_vel: Maximum joint velocity (rad/s) enforced by the
            trapezoidal filter during normal teleoperation.  Limits how fast
            any single joint can move toward a new IK target.  Defaults to
            1.0 rev/s (~360 °/s).
        teleop_max_accel: Maximum joint acceleration (rad/s²) enforced by the
            trapezoidal filter.  Defaults to 3π rad/s² (1.5 rev/s²,
            540 °/s²), lowered from 3.5 rev/s² so the catch-up after a
            controller re-acquires optical tracking (the held pose jumps to
            the real one) eases in instead of snapping.  Since the filter
            became a critically damped linear tracker, smoothness of ordinary
            motion comes from the tracker itself, not this clamp: replaying
            recorded teleop showed resonance-band excitation identical at 2.0
            and 3.5 rev/s², while the lower cap saturated ~4% of moving time —
            felt as lag-then-surge "jumpiness" on fast moves (vibration
            windows correlated 5.5× with saturation). Raise it if fast hand
            motion starts to lag and surge.
        ik_alpha: Blend factor for the exponential moving average applied to
            the IK output before the trapezoidal filter.  Range ``(0, 1]``
            where ``1.0`` disables smoothing.  Lower values kill more
            high-frequency jitter at the cost of a small fixed lag
            (``~(1-alpha)/alpha`` frames).  Defaults to ``0.3`` (~20 ms lag
            at 120 Hz), favouring smoothness over minimum latency.
        command_notch_hz: Notch centres (Hz) on the joint command, between
            the IK EMA and the trapezoidal tracker (see
            :class:`~almond_axol.teleop.filter.NotchFilter`) — for the arm's
            structural modes the joint loops cannot see or damp. Empty (the
            default) = off. Candidates on the jelly robot: 5.5 (the wrist
            IMU's 3-15 Hz peak) and ~2.1.
        command_notch_q: Quality factor of those notches (bandwidth f0/Q).
        pose_cutoff: Pole frequency (Hz) of the lag-compensated low-pass
            applied to raw VR controller positions, quaternions, and elbow
            positions **before** they enter the IK solver (see
            :class:`~almond_axol.teleop.filter.LagCompensatedLowPass` for why
            this replaced the One Euro filter, and for the real-session
            replay that set this value and the filter's lag-compensation
            fraction).  Lower values reject more tremor but the trade is
            steep — the raw stream's 3-12 Hz noise grows with hand speed
            and sits barely 1.5 octaves above intentional motion — so this
            stage only trims the band (~81% pass at 2.5 Hz); the resonance
            itself is handled by pose-tracked host damping on the robot
            side.
        position_multiplier: Scale factor applied to the controller's
            **position** displacement (not orientation) when mapping hand
            motion to the end-effector target.  ``1.0`` is 1:1 motion;
            ``2.0`` moves the arm twice as far as the hand, which helps cover
            the robot's full reach when the arm is longer than the operator's.
            Applied to both the end-effector and elbow position deltas so the
            arm posture scales coherently.  Defaults to ``1.0``.
        rotation_multiplier: Scale factor applied to the controller's
            **orientation** displacement (not position) when mapping hand
            motion to the end-effector target.  The relative rotation of the
            controller since engage is converted to axis-angle and its angle
            is scaled by this factor; ``1.0`` is 1:1 motion, ``2.0`` rotates
            the end-effector twice as far as the wrist.  Defaults to ``1.0``.
        disengage_timeout: Auto-disengage when no VR pose frame has arrived
            for this many seconds while teleop is engaged — the operator left
            VR (headset doffed, session exited without pressing X/Y) or the
            link dropped.  Without it the engage toggle survives the gap, so
            the next frames after re-entering VR are tracked against the old
            engage snapshot and the arms jerk toward wherever the controllers
            now are.  After the disengage the arms hold position wherever
            they are — a lost link never moves the robot on its own — until
            the operator deliberately re-engages (a fresh engage snapshot, so
            motion resumes relative to the controllers' new pose) or presses
            reset.  The headset streams poses at 72+ Hz while presenting,
            so anything beyond a few hundred ms is a real gap, not jitter.
            ``0`` disables the timeout.  Defaults to ``0.5`` s.
        record: File prefix for the teleop flight recorder (see
            :mod:`almond_axol.teleop.recorder`).  A bare name (``rec1``)
            records into ``~/.almond/recordings/``, where ``axol
            motion.build`` finds it; a path prefix (``/tmp/jit``) is used
            verbatim.  When set, every stage of the teleop pipeline — raw
            VR pose, filtered pose, IK output, smoothed command, measured
            joints, and the Rust core's motor-facing command/torque internals
            — is captured to ``<prefix>_{ik,cmd,meas,rt}.npz``. The measured
            and Rust stages run at the native 240 Hz core rate. The capture
            covers the **latest engage→disengage segment** (last ~5 minutes
            of it): recording starts at engagement, Python stages write on
            disengage, the compact Rust stage finalizes when the core disarms,
            and re-engaging starts the segment over. The same prefix overwrites
            on the next run. For ``axol
            motion.build`` or ``axol diag.offline``.  ``None`` (the
            default) disables recording entirely.
        absolute_mode: Mantis mapping. Instead of re-applying
            controller *deltas* onto the robot's engage-time FK pose (normal
            teleop), the engage rising edge solves a world-anchored robot
            **base transform** — gravity-aligned, positioned/oriented so the
            rest-pose FK gripper poses coincide with the two controllers'
            current poses — and every subsequent frame maps the controller
            pose 1:1 into that fixed base frame as an absolute IK target.
            Engaging is therefore the alignment act: the operator holds both
            grippers at the agreed start pose (matching the robot's rest
            pose relative to the task scene) and squeezes both grips. The
            offset between each controller and its gripper TCP is applied from
            ``tcp_transform_left/right`` when known. Without that transform,
            the engage snapshot aligns the starting pose only; later poses are
            mount-dependent and unsuitable for production collection. Elbow
            hints are ignored in this mode — human
            elbow positions say nothing about the robot's preferred null-space
            posture. ``position_multiplier`` / ``rotation_multiplier`` do not
            apply (the mapping is 1:1 by construction). Defaults to ``False``.
        base_height: Optional fixed height (metres) of the robot base origin
            above the VR floor (the WebXR ``local-floor`` reference space) in
            ``absolute_mode``. When set, the engage-time base fit pins the
            base's vertical position to it — matching the robot's real
            mounting height so datasets stay consistent across operators of
            different heights. ``None`` (default) lets the fit take the
            vertical position from the held grippers.
        tcp_transform_left: Tracker→gripper SE(3) transform for the left rig
            as ``[x, y, z, qx, qy, qz, qw]`` (gripper frame expressed in the
            tracker's local frame) — the rig's factory design constant, or a
            per-unit override from ``~/.almond/mantis/tcp_transform.json``.
            When set, ``absolute_mode`` maps each tracked pose through it —
            recorded TCP poses become mount-independent and wrist rotations
            stop smearing into position error. ``None`` falls back to a
            start-pose-only engage alignment, which is useful for bring-up but
            not production Cartesian data.
        tcp_transform_right: Same for the right rig.
        tracker_key: Quest controller datum key (for example
            ``"quest:meta-quest-touch-plus:grip"``). Hardware sources always
            resolve their distinct left/right ``survive:<id>`` bindings from
            tracker config; one singular key
            cannot safely identify both devices. ``None`` (default) selects a
            sole saved Quest profile when unambiguous.
        quest_controller_profile: Expected WebXR controller profile for a
            calibrated Quest rig (for example ``"oculus-touch-v3"``). A
            profile-scoped transform key of the form
            ``quest:<profile>:<space>`` fills this automatically. Absolute
            tracking fails closed when a connected controller reports a
            different profile or omits profile metadata.
        quest_pose_space: Expected WebXR controller pose datum: ``"grip"``
            for production Mantis capture, or ``"target-ray"`` only for
            uncalibrated compatibility bring-up. Filled from a profile-scoped
            Quest transform key alongside ``quest_controller_profile``.
        urdf_viewer_world_aligned: Whether the active pose producer's world is
            registered to the viewer headset's local-floor world. ``None``
            chooses True for Quest and False for Lighthouse. External
            tracker sessions keep the Quest video/HUD viewer useful but hide
            the spatial URDF overlay unless an operator explicitly asserts an
            out-of-band world registration.
    """

    rest_pose_left: np.ndarray = field(
        default_factory=lambda: np.array(
            [
                -0.025 * 2 * math.pi,
                0.0,
                0.0,
                0.05 * 2 * math.pi,
                0.0,
                0.0,
                -0.025 * 2 * math.pi,
            ],
            dtype=np.float32,
        )
    )
    rest_pose_right: np.ndarray = field(
        default_factory=lambda: np.array(
            [
                0.025 * 2 * math.pi,
                0.0,
                0.0,
                -0.05 * 2 * math.pi,
                0.0,
                0.0,
                0.025 * 2 * math.pi,
            ],
            dtype=np.float32,
        )
    )
    frequency: float = 120.0
    ik_frequency: float = 120.0
    reset_speed: float = 0.1 * 2 * math.pi
    reset_min_duration: float = 1.5
    reset_rest_weight: float = 50.0
    reset_limit_weight: float = 100.0
    reset_collision_margin: float = 0.025
    mink_reset_collision_margin: float = 0.01
    reset_collision_weight: float = 100.0
    reset_max_iterations: int = 10
    reset_torque_threshold: float = 6.0
    teleop_torque_threshold: float = 0.0
    reset_gravity_comp_kd: float = 0.25
    hold_to_engage: bool = False
    haptics: bool = True
    haptic_near: bool = False
    haptic_torque: float = 6.0
    haptic_held_load: bool = True
    park_to_zero: bool = True
    start_motors: bool = True
    reengage: ReengageMode = "clutch"
    reengage_ramp_speed: float = 0.15
    reengage_ramp_min_s: float = 0.75
    box_mode: bool = False
    box_lead_hand: Literal["right", "left"] = "right"
    gripper: Literal["parallel", "parcel_v1", "parcel_v2", "parcel"] | None = None
    box_flush_deg: float = 39.0
    box_grasp: Literal["straight", "flush"] = "straight"
    box_face_left: Literal["auto", "+x", "-x"] = "auto"
    box_face_right: Literal["auto", "+x", "-x"] = "auto"
    box_grip_tilt: float = 0.0
    box_width_speed: float = 0.08
    box_width_min: float = 0.0
    box_width_max: float = 0.70
    box_align_duration: float = 1.5
    box_elbow_out: float = 0.0
    box_elbow_weight: float = 10.0
    box_stow_height: float = 0.15
    box_stow_reach: float = 0.15
    box_stow_speed: float = 0.12
    box_wrist_torque: float = 5.0
    box_squeeze_torque: float = 0.0
    box_squeeze_lean: float = 1.0
    box_squeeze_trim: float = 5.0
    box_squeeze_force: float = 0.0
    engage_max_vel: float = 0.1 * 2 * math.pi
    engage_duration: float = 1.0
    teleop_max_vel: float = 1.0 * 2 * math.pi
    teleop_max_accel: float = 3.0 * math.pi
    ik_alpha: float = 0.3
    pose_cutoff: float = 2.5
    command_notch_hz: list[float] = field(default_factory=list)
    command_notch_q: float = 2.0
    position_multiplier: float = 1.0
    rotation_multiplier: float = 1.0
    disengage_timeout: float = 0.5
    record: str | None = None
    absolute_mode: bool = False
    base_height: float | None = None
    tcp_transform_left: list[float] | None = None
    tcp_transform_right: list[float] | None = None
    tracker_key: str | None = None
    quest_controller_profile: str | None = None
    quest_pose_space: str | None = None
    urdf_viewer_world_aligned: bool | None = None


def adopt_robot_gripper(config: VRTeleopConfig, gripper: str) -> None:
    """Set ``config.gripper`` to the robot's fitted gripper.

    The robot's ``AxolConfig.gripper`` is the one source of truth (it also
    sets the jaws' close direction and the calibration's stroke check); a
    teleop value that disagrees with it is replaced, with a warning. An
    earlier name for the same gripper (``"parcel"``) is not a disagreement.
    """
    if (
        config.gripper is not None
        and GRIPPER_ALIASES.get(config.gripper, config.gripper) != gripper
    ):
        _logger.warning(
            "teleop gripper=%r ignored: the robot is configured for the %s "
            "gripper (set axol.gripper to change it)",
            config.gripper,
            gripper,
        )
    config.gripper = gripper


def apply_mantis_teleop_profile(
    config: VRTeleopConfig, *, tracker_source: str | None = None
) -> None:
    """Force the Mantis mapping/faithfulness profile in place.

    Shared by ``collect-data --mantis`` and ``teleop --mantis`` so the two flows
    behave identically: ``absolute_mode`` (the engage squeeze is the start-pose
    alignment act), toggle-style lock semantics, and transparent smoothing —
    the EMA and trapezoid filters exist to protect a physical arm and only add
    lag between the solution and where the hand actually was, so with no arm to
    protect the joints should follow the raw IK output. Managed bridges use an
    acknowledged low→high edge when automatically freezing or re-engaging, so
    ``hold_to_engage`` must be disabled; otherwise that required low release
    would act as a dead-man disengage. The pose low-pass cutoff is raised for
    the same reason: its rest-tremor smoothing costs lag at slow speeds, which
    on the rig is pure pose↔image misalignment (and visible slack in the
    headset's URDF overlay); a higher cutoff keeps the solution pinned to the
    hand at the price of passing through a little tremor.

    Also resolves the tracker→gripper transform per side into
    ``tcp_transform_left`` / ``tcp_transform_right``, first match wins:
    explicitly set config values; the override-file entry for the active
    tracker (the Quest ``config.tracker_key`` or the hardware source's distinct
    per-side binding — see
    :func:`almond_axol.mantis.calibration.tracker_key_for_side`); the rig's
    factory design transform for the tracker family
    (:data:`~almond_axol.mantis.calibration.DESIGN_TCP_TRANSFORMS` — a design
    constant, so it applies out of the box). A legacy unkeyed override is
    considered only when no active source is declared; a Mantis run never
    applies a transform measured with an unknown tracker. A tracker with none
    of these is warned about loudly: the session
    would otherwise silently record uncalibrated (engage-snapshot) TCP poses.
    """
    config.absolute_mode = True
    config.hold_to_engage = False
    config.park_to_zero = False
    config.ik_alpha = 1.0
    config.teleop_max_vel = 1e6
    config.teleop_max_accel = 1e6
    config.engage_max_vel = 1e6
    config.pose_cutoff = 5.0
    if config.urdf_viewer_world_aligned is None:
        config.urdf_viewer_world_aligned = tracker_source != "lighthouse"

    if tracker_source == "quest" and config.tracker_key is not None:
        from ..mantis.calibration import parse_quest_tracker_key

        quest_datum = parse_quest_tracker_key(config.tracker_key)
        if quest_datum is not None:
            profile, pose_space = quest_datum
            if config.quest_controller_profile not in (None, profile):
                raise ValueError(
                    "Quest tracker_key profile conflicts with "
                    f"quest_controller_profile: {profile!r} != "
                    f"{config.quest_controller_profile!r}"
                )
            if config.quest_pose_space not in (None, pose_space):
                raise ValueError(
                    "Quest tracker_key pose space conflicts with "
                    f"quest_pose_space: {pose_space!r} != "
                    f"{config.quest_pose_space!r}"
                )
            config.quest_controller_profile = profile
            config.quest_pose_space = pose_space

    if config.tcp_transform_left is None or config.tcp_transform_right is None:
        from ..mantis.calibration import (
            INVALID_TRANSFORM_ENTRY,
            LEGACY_TRACKER_KEY,
            MANTIS_TCP_TRANSFORM_FILE,
            design_transform_for,
            has_conflicting_transform_override,
            load_tcp_transforms,
            parse_quest_tracker_key,
            select_quest_transform_key,
            tracker_key_for_side,
        )

        entry_statuses: dict[tuple[str, str], str] = {}
        document_errors: list[str] = []
        saved = load_tcp_transforms(
            entry_statuses=entry_statuses,
            document_errors=document_errors,
        )
        if tracker_source == "quest" and config.tracker_key is None:
            config.tracker_key = select_quest_transform_key(saved)
            if config.tracker_key is not None:
                _logger.info(
                    "Mantis Quest: selected the sole profile-scoped transform %r.",
                    config.tracker_key,
                )
        if tracker_source == "quest" and config.tracker_key is not None:
            quest_datum = parse_quest_tracker_key(config.tracker_key)
            if quest_datum is not None:
                profile, pose_space = quest_datum
                if config.quest_controller_profile not in (None, profile):
                    raise ValueError(
                        "Quest transform profile conflicts with "
                        f"quest_controller_profile: {profile!r} != "
                        f"{config.quest_controller_profile!r}"
                    )
                if config.quest_pose_space not in (None, pose_space):
                    raise ValueError(
                        "Quest transform pose space conflicts with "
                        f"quest_pose_space: {pose_space!r} != "
                        f"{config.quest_pose_space!r}"
                    )
                config.quest_controller_profile = profile
                config.quest_pose_space = pose_space
        # Quest has one profile/pose-space datum shared by handedness. Hardware
        # sources bind two distinct device IDs, so a singular override must not
        # make the left device's calibration authorize the right rig.
        tracker_override = (
            config.tracker_key
            if tracker_source == "quest"
            or (
                tracker_source is None
                and config.tracker_key is not None
                and config.tracker_key.split(":", 1)[0] == "quest"
            )
            else None
        )
        for side in ("left", "right"):
            attr = f"tcp_transform_{side}"
            if getattr(config, attr) is not None:
                continue
            key, reason = tracker_key_for_side(
                side,
                override=tracker_override,
                source=tracker_source,
            )
            entries = saved.get(side, {})
            design = design_transform_for(side, key)
            scoped_quest_key = parse_quest_tracker_key(key)
            blocked_override = (
                bool(document_errors)
                or entry_statuses.get((side, key)) == INVALID_TRANSFORM_ENTRY
                or has_conflicting_transform_override(
                    side,
                    key,
                    saved,
                    entry_statuses,
                )
            )
            if key in entries and not (
                tracker_source == "quest" and scoped_quest_key is None
            ):
                setattr(config, attr, entries[key])
                _logger.info(
                    "Mantis %s: loaded tracker→gripper calibration for tracker %r (%s).",
                    side,
                    key,
                    reason,
                )
            elif tracker_source is None and LEGACY_TRACKER_KEY in entries:
                setattr(config, attr, entries[LEGACY_TRACKER_KEY])
                _logger.warning(
                    "Mantis %s: no transform for the active tracker %r (%s) — "
                    "falling back to a LEGACY entry measured with an unknown "
                    "tracker. If the tracker changed since, this transform "
                    "is wrong; re-key or delete the entry in %s.",
                    side,
                    key,
                    reason,
                    MANTIS_TCP_TRANSFORM_FILE,
                )
            elif blocked_override:
                _logger.warning(
                    "Mantis %s: calibration state for tracker %r is unreadable, "
                    "stale, invalid, or scoped to another device of this family. "
                    "Refusing to hide it with the standard factory transform; "
                    "fix, re-key, or remove the conflicting state in %s.",
                    side,
                    key,
                    MANTIS_TCP_TRANSFORM_FILE,
                )
            elif design is not None:
                setattr(config, attr, design)
                _logger.info(
                    "Mantis %s: using the rig's factory tracker→gripper transform "
                    "for tracker %r (%s) — a design constant of the standard "
                    "mount. A per-unit entry in %s overrides it.",
                    side,
                    key,
                    reason,
                    MANTIS_TCP_TRANSFORM_FILE,
                )
            else:
                from ..mantis.calibration import candidate_transform_for

                candidate_note = (
                    " A CAD candidate exists, but it is intentionally not "
                    "applied until the live tracker datum and orientation are "
                    "bench-verified."
                    if candidate_transform_for(side, key) is not None
                    else ""
                )
                _logger.warning(
                    "Mantis %s: NO tracker→gripper transform for the active "
                    "tracker %r (%s) — no factory design constant covers this "
                    "tracker family and %s has no entry for it. Absolute mode "
                    "will absorb the whole controller→gripper offset into the "
                    "engage snapshot, so recorded TCP poses will be "
                    "mount-dependent and wrist rotations will smear into "
                    "position error. Add a measured transform to the file "
                    "before collecting data.%s",
                    side,
                    key,
                    reason,
                    MANTIS_TCP_TRANSFORM_FILE,
                    candidate_note,
                )

    # Saved transforms were validated while loading, but explicit dotted CLI
    # / control-panel Advanced values bypass the file loader. Validate the
    # final value from every source before the IK worker can slice it into a
    # position and quaternion. Normalizing here also gives explicit values
    # the same behavior as saved calibration entries.
    from ..mantis.calibration import validate_tcp_transform

    for side in ("left", "right"):
        attr = f"tcp_transform_{side}"
        transform = getattr(config, attr)
        if transform is None:
            continue
        try:
            setattr(config, attr, validate_tcp_transform(transform))
        except ValueError as exc:
            raise ValueError(
                f"Mantis {side} tracker→gripper TCP transform is invalid: {exc}"
            ) from exc
