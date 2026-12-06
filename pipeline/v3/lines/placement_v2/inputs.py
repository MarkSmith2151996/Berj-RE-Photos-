"""Prepare placement inputs using only local, offline-capable producers."""
import cv2 as cv
import numpy as np


def associations(pattern):
    """Associate derived divider/zone vectors to the closest finite stall row."""
    zones = []
    for e in pattern.get('elements', []):
        if e['type'] not in ('hatch_outline', 'divider', 'ada_stall'):
            continue
        p = np.asarray(e['feet'], float)
        def distance(row):
            s = np.asarray(row['lines_ft'], float)
            a, b = s[:,0], s[:,1]
            d = b-a
            t = np.clip(((p.mean(0)-a)*d).sum(1)/np.maximum((d*d).sum(1),1e-6),0,1)
            return np.linalg.norm(a+t[:,None]*d-p.mean(0),axis=1).min()
        owner = e.get('row') or min(pattern['rows'], key=distance)['id']
        zones.append(dict(id=e['id'], row=owner,
                          type='striped_zone' if e['type']=='hatch_outline' else e['type'],
                          settings=dict(outline_ft=p.tolist(), stripe_angle_deg=0)))
    return dict(zones=zones)


def prepare(args, shape):
    from .__main__ import dump, image, load, semantic
    from ...outline import lot_outline_lines as outline
    out = args.out/'inputs'
    out.mkdir(exist_ok=True)
    receipt = {}
    for name, why in {
        'color_map':'RE-035 color-map generation needs vision; supply a reviewed map',
        'pattern':'RE-038 pattern.analyze needs overhead imagery, which this command does not fetch; supply derived vectors',
        'keep':'Existing detection cannot infer reviewed permanent-object/keep decisions; supply the keep mask',
    }.items():
        if getattr(args,name) is None:
            raise ValueError(why)
        receipt[name] = 'supplied'
    def maskfile(name, mask):
        path = out/(name+'.png')
        if not cv.imwrite(str(path), mask.astype('uint8')*255):
            raise OSError(f'Cannot write {path}')
        return path
    if args.lot is None:
        img, idx, cars = outline.inputs(args.image, args.color_map, args.cars)
        contours, *_ = outline.run(img, idx, cars)
        args.lot = maskfile('lot', outline.mask(contours, shape) > 0)
        receipt['lot'] = 'RE-035 offline line candidate; no RE-036 vision certification'
    else:
        receipt['lot'] = 'supplied'
    lot = image(args.lot, cv.IMREAD_GRAYSCALE) > 0
    if args.cars is None:
        if not args.detector_weights or not args.detector_weights.is_file() or args.detector_weights.suffix != '.pt':
            raise ValueError('Supply --cars or --detector-weights pointing to existing local YOLO .pt weights')
        from ...lane1.models import detector
        detections = detector(image(args.image),'coco',lot,weights=args.detector_weights.resolve(),vehicle_masks=True)
        dump(out/'detections.json',detections)
        mask = np.zeros(shape, 'uint8')
        for obj in detections['rows']:
            if 'polygon' in obj:
                cv.fillPoly(mask, [np.array(obj['polygon'], 'int32')], 1)
            else:
                l,t,r,b=obj['bbox']; cv.rectangle(mask,(l,t),(r,b),1,-1)
        args.cars = maskfile('cars', mask)
        receipt['cars'] = 'local lane1 detector; independent keep mask still required'
    else:
        receipt['cars'] = 'supplied'
    if args.camera is None:
        from .. import camera, layout
        if not all((args.original,args.sensor_width_mm,args.stall_step_ft)):
            raise ValueError('Camera lock requires --original, --sensor-width-mm and --stall-step-ft')
        if args.camera_rows:
            doc = load(args.camera_rows)
            if isinstance(doc,dict):
                doc = doc.get('camera_lock',doc)['rows']
            rows = [(r['indices'],r['lines_px'],r.get('color','white')) for r in doc]
        else:
            _, buildings = semantic(args.color_map, shape)
            allowed = lot & ~buildings & ~(image(args.cars,0)>0) & ~(image(args.keep,0)>0)
            rows = layout.row_tracks(layout.discover(image(args.image), allowed))
        _, cal = camera.lock(shape,args.original,rows,sensor_width_mm=args.sensor_width_mm,stall_step_ft=args.stall_step_ft)
        args.camera = out/'camera.json'
        dump(args.camera,cal)
        if not cal['accepted']:
            raise ValueError(f'Camera lock did not pass its calibration checks; see {args.camera}; supply a reviewed --camera or indexed --camera-rows')
        receipt['camera'] = 'camera.lock: ' + ('supplied indexed rows' if args.camera_rows else 'automatic photo row tracks')
    else:
        receipt['camera'] = 'supplied'
    dump(out/'preparation.json',receipt)
