"""巡航主线程已刹停、后台识别已暂停时，对首批疑似做同帧双标识复检。"""
import math
import time

import cv2

from src.core.file_util import atomic_write_json
from src.image.detection_assets import write_image
from src.image.minimap_special_icon import detect_egg_minimap, detect_world_marker, world_buoy_matches_kind
from src.map.wasd_navigation import NavigationError


DURATION = 3.0
INTERVAL = .15


def _centers(frame, detector):
    """只使用这张原始截图的类别证据。历史跟踪、闪光和低分候选都不算。"""
    icons = detector.detect(frame, world_visible=True)
    if detector.status.get('state') in ('load_error', 'inference_error'):
        raise ValueError('小地图识别模型不可用')
    eggs = [tuple(map(float, e[0])) for e in detect_egg_minimap(frame, world_visible=True)]
    scale = frame.shape[0] / 1080.
    strong = [i for i in icons if i.confidence >= .90 and getattr(i, 'mode', None) != 'tracked'
              and not any(math.dist(e, i.center) <= 6*scale for e in eggs)]
    mini = [tuple(map(float, i.center)) for i in strong]
    world = [tuple(map(float, c)) for c, _ in detect_world_marker(frame, world_visible=True)
             if world_buoy_matches_kind(frame, c, 'special')]
    return dict(minimap=mini, world=world, eggs=eggs, scores=[float(i.confidence) for i in strong])


def _pairs(records, hits, scale):
    """同一枚小地图图标或浮标不能给多个候选背书。优先核对原小地图中心。"""
    mini, world = hits['minimap'], hits['world']
    if not mini or not world:
        return {}
    candidates = []
    for r in records:
        if r.get('source') == 'world_marker_fallback':
            center = r.get('buoy_icon_center')
            if center and len(mini) == 1:
                for j, marker in enumerate(world):
                    gap = math.dist(center, marker)
                    if gap <= 100*scale:
                        candidates.append((1, gap, r['id'], 0, j))
        else:
            center = (r.get('icon') or {}).get('center')
            if not center:
                continue
            for i, point in enumerate(mini):
                gap = math.dist(center, point)
                if gap > 16*scale or any(math.dist(center, e) <= gap for e in hits['eggs']):
                    continue
                for j in range(len(world)):
                    candidates.append((0, gap, r['id'], i, j))
    used_mini, used_world, matches = set(), set(), {}
    for _, _, key, i, j in sorted(candidates):
        if key in matches or i in used_mini or j in used_world:
            continue
        used_mini.add(i)
        used_world.add(j)
        matches[key] = dict(minimap=mini[i], world=world[j])
    return matches


def _check_active(task):
    if (not task.enabled or task.paused or task.executor.paused or task.executor.exit_event.is_set()
            or task._patrol_interrupted or task._flight._held_keys):
        raise NavigationError('首次疑似复检中断，巡航已暂停或按键未释放')
    task._first_check_input('capture')


def cancel_auto_move(task, *, clock=time):
    """松开 W 不会解除游戏内的移动锁。只有收到另一方向键的释放回执才可复检。"""
    flight = task._flight
    direction = flight.direction_held
    key = 'A' if direction == 'S' else 'S'
    flight.release_all()
    clock.sleep(.06)
    _check_active(task)
    try:
        pulse = flight.cardinal_pulse(key, .10, max_wall_seconds=.5, screen_guard=task._patrol_cruise_guard)
    finally:
        flight.release_all()
    if not pulse or not pulse.release_confirmed or pulse.interruption_reason or flight._held_keys:
        raise NavigationError(f'首次疑似复检未能确认 {key} 键刹停，停止巡航')
    return key


def _save_rescan(store, target, frame, center, pose, timestamp, confidence):
    from src.image.actual_special_kibo import IconObservation
    from src.image.minimap_special_icon import minimap_icon_geometry, minimap_icon_edge_clamped
    (cx,cy), _ = minimap_icon_geometry(frame.shape[1], frame.shape[0])
    x, y = center
    offset = (x-cx,y-cy)
    detected = IconObservation(center, (round(x-16), round(y-16), 32,32), confidence,
        minimap_icon_edge_clamped(offset, scale=frame.shape[0]/1080.), offset,
        math.degrees(math.atan2(offset[0], -offset[1])) % 360)
    store.observe([detected], frame, world_visible=True, confirmed=True, persist=False, rescan=target,
                  pose=pose, pose_verified=pose is not None, pose_error=3*store.units, timestamp=timestamp)
    result = store.records[-1]
    result.update(route_id=target['id'], rescan_source=target['images'])
    return result


def review_stationary(task, journal, *, clock=time, records=None, motion=None, camera=None, nav=None):
    store = journal.sightings
    if records is None:
        with journal._shared_runtime.lock:
            records = [r for r in store.records if r.get('first_review', {}).get('status') == 'pending']
    if not records:
        return
    _check_active(task)
    ids = [r['id'] for r in records]
    task.log_info(f"首次疑似 {', '.join(ids)}，已停下，连续截图复检 3 秒")
    folder = 'rescan' if records[0].get('rescan_target') else 'first_review'
    directory = store.directory / folder / ids[0]
    frames, proof = [], {}
    rescan_evidence = None
    started = previous = due = clock.perf_counter()
    deadline = started + DURATION
    while clock.perf_counter() < deadline:
        _check_active(task)
        now = clock.perf_counter()
        if now >= deadline:
            break
        if now < due:
            clock.sleep(min(.05, due-now, deadline-now))
            continue
        due = now + INTERVAL
        frame = task.next_frame()
        stamp = task.timestamp_for_frame(frame)
        if not isinstance(stamp, (float, int)) or not previous < stamp <= deadline:
            continue
        previous = task._first_capture(frame, previous)
        if task._diagnostic_screen(frame, force=True) != 'world':
            continue
        entry = dict(image=f'{len(frames)+1:03d}.jpg', elapsed=round(stamp-started, 4))
        frames.append(entry)
        try:
            hits = _centers(frame, journal.detector)
            entry.update(hits)
            matches = _pairs(records, hits, frame.shape[0]/1080.)
            entry['matched'] = list(matches)
            for key, pair in matches.items():
                proof.setdefault(key, dict(frame=len(frames), frame_size=[frame.shape[1], frame.shape[0]], **pair))
                if folder == 'rescan' and rescan_evidence is None:
                    from src.map.review_motion import _position
                    measured = _position(nav, frame, stamp, store.units)
                    center = pair['minimap']
                    rescan_evidence = (frame.copy(), center, measured,
                                       clock.time()-(clock.perf_counter()-stamp), hits['scores'][hits['minimap'].index(center)])
        except (ValueError, RuntimeError, cv2.error) as exc:
            entry['error'] = str(exc)[:200]
        if not write_image(directory / entry['image'], frame, [cv2.IMWRITE_JPEG_QUALITY, 88]):
            entry['image'] = None
    _check_active(task)
    elapsed = round(clock.perf_counter()-started, 3)
    valid = sum('matched' in f for f in frames)
    if valid < 2:
        raise NavigationError('首次疑似复检缺少连续的有效游戏画面，已停止巡航，未作分类')
    saved = sum(bool(f['image']) for f in frames)
    try:
        atomic_write_json(directory / 'frames.json', dict(ids=ids, duration=elapsed, frames=frames,
                                                         motion=motion, camera=camera))
    except OSError as exc:
        task.log_info(f'复检记录写入失败：{exc}')
    if saved < len(frames):
        task.log_info(f'复检截图写入不完整，已保存 {saved}/{len(frames)} 张')
    with journal._shared_runtime.lock:
        for record in records:
            key = record['id']
            match = proof.get(key)
            status = 'confirmed' if match else 'other'
            target = record.get('rescan_target')
            if target:
                target.update(status=status, folder=f'{folder}/{ids[0]}', frames=valid)
                if not match or rescan_evidence is None:
                    target['status'] = 'other'
                    continue
                record = _save_rescan(store, target, *rescan_evidence)
                record['first_review'] = dict(trigger='rescan')
                target['record_id'] = record['id']
            record['first_review'].update(status=status, duration=elapsed, frames=valid, saved=saved,
                                          folder=f'{folder}/{ids[0]}', proof=match, camera=camera,
                                          brake_retries=(motion or {}).get('brake_retries', 0),
                                          position=(motion or {}).get('position'))
            record.update(suspected=False, classification='special_kibo' if match else 'background',
                          world_buoy_confirmed=bool(match))
            record.pop('suspected_reason', None)
            if match:
                if record['id'] not in journal._unnotified_ids:
                    journal._unnotified_ids.append(record['id'])
                record['world_marker_confirmed_at'] = clock.time() - elapsed + frames[match['frame']-1]['elapsed']
        store.review_requested = any(r.get('first_review', {}).get('status') == 'pending' for r in store.records)
        journal._publish_live_snapshot()
    for key in ids:
        label = '同帧双标识，确认特殊奇波' if key in proof else '未同时检出双标识，归为其他'
        task.log_info(f'首次复检 [{key}] {valid} 帧，{label}')
