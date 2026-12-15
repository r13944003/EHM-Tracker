import os
import cv2
import torch
import imageio
import numpy as np
import os.path as osp
import math,shutil,json,pickle,torchvision
from pytorch3d.renderer import PointLights
from tqdm.auto import tqdm
from PIL import Image
from .utils.graphics import GS_Camera
from .utils.lmdb import LMDBEngine
from .utils.rprint import rlog as log
from .utils.video import images2video
from .modules.dwpose import inference_detector
from .utils.landmark_runner import LandmarkRunner
from .modules.smplx.utils import orginaze_body_pose
from .configs.argument_config import ArgumentConfig
from .modules.renderer.util import weak_cam2persp_cam,cam2persp_cam_fov,cam2persp_cam_fov_body
from .modules.refiner.flame_refiner import FlameOptimizer
from .modules.refiner.ehm_refiner import EhmOptimizer
from .configs.data_prepare_config import DataPreparationConfig
from .utils.io import load_config, write_dict_pkl, load_dict_pkl
from .utils.crop import crop_image, parse_bbox_from_landmark_lite, crop_image_by_bbox, _transform_pts
from .utils.helper import load_onnx_model, instantiate_from_config, image2tensor, image2tensor, get_machine_info
from .modules.refiner.smplx_utils import smplx_joints_to_dwpose

class DataPreparePipeline(object):
    def __init__(self, data_prepare_cfg: DataPreparationConfig):
        self.cfg = data_prepare_cfg
        self.device = self.cfg.device

        self.dwpose_detector = instantiate_from_config(load_config(self.cfg.dwpose_cfg_path))
        self.dwpose_detector.warmup()
        self.sapiens2 = None
        if getattr(self.cfg, 'kp2d', 'dwpose') != 'dwpose':
            from .modules.sapiens2.kp2d import Sapiens2Kp2d
            self.sapiens2 = Sapiens2Kp2d(self.cfg.sapiens2_onnx_path)
        self._last_sapiens2 = None
        self.pixie_encoder = instantiate_from_config(load_config(self.cfg.pixie_cfg_path))
        self.pixie_encoder.to(self.device)
        self.matte = instantiate_from_config(load_config(self.cfg.matting_cfg_path))
        self.matte.to(self.device)

        self.lmk70_detector = load_onnx_model(load_config(self.cfg.kp70_cfg_path))
        self.mp_detector   = instantiate_from_config(load_config(self.cfg.mp_cfg_path))
        self.mp_detector.warmup()
        self.teaser_encoder = load_onnx_model(load_config(self.cfg.teaser_cfg_path))
        self.hamer_encoder = load_onnx_model(load_config(self.cfg.hamer_cfg_path))
        self.landmark_runner = LandmarkRunner(ckpt_path=self.cfg.kp203_path, onnx_provider=self.device)
        self.landmark_runner.warmup()

        self.flame_opt = FlameOptimizer(self.cfg.flame_assets_dir, device=self.device, image_size=self.cfg.head_crop_size,tanfov=self.cfg.tanfov)
        self.ehm_opt   = EhmOptimizer(self.cfg.flame_assets_dir, self.cfg.smplx_assets_dir, self.cfg.mano_assets_dir, 
                                        device=self.device, body_image_size=self.cfg.body_hd_size, head_image_size=self.cfg.head_crop_size,tanfov=self.cfg.tanfov,
                                        vposer_ckpt=self.cfg.vposer_ckpt_dir)
        
        self.flame = self.flame_opt.flame
        self.ehm_opt.ehm.flame = self.flame                      
        self.ehm_opt.head_renderer = self.flame_opt.renderer 
        self.ehm = self.ehm_opt.ehm
        self.head_renderer = self.flame_opt.renderer
        self.body_renderer = self.ehm_opt.body_renderer

    def get_video_name(self, video_fp, using_last_k=1):
        aa_names  = []
        sub_names = video_fp.split(os.sep)
        for ii, xx in enumerate(sub_names):
            if ii >= len(sub_names) - using_last_k:
                aa_names.append(xx)
        if aa_names[0].startswith('__'): aa_names[0] = aa_names[0][2:]
        if aa_names[-1].endswith('.mp4'):
            aa_names[-1] = aa_names[-1].split('.')[0]
        return '__'.join(aa_names)

    def get_union_human_box_in_video(self, video_fp,frame_interval=1):
        reader = imageio.get_reader(video_fp)
        num_frames = reader.count_frames()
        union_bbox = []
        for idx in tqdm(range(0,num_frames,frame_interval),desc='Getting unioned bbox ...'):
            img_rgb=reader.get_data(idx)
            try:
                bbox = inference_detector(self.dwpose_detector.pose_estimation.session_det, img_rgb)[0]
                union_bbox.append(bbox)
            except Exception as e:
                pass
        
        if len(union_bbox) == 0:
            return None
        uu = np.array(union_bbox)
        ul, ut, ur, ub = uu[:, 0].min(), uu[:, 1].min(), uu[:, 2].max(), uu[:, 3].max()
        ucx, ucy = (ul + ur) / 2, (ut + ub) / 2
        usize = max(ur - ul, ub - ut)
        union_box = [ucx - usize / 2, ucy - usize / 2, ucx + usize / 2, ucy + usize / 2]
        return union_box

    def cvt_weak_cam_to_persp_cam(self, wcam):
        R, T = weak_cam2persp_cam(wcam, focal_length=self.cfg.focal_length, z_dist=self.cfg.z_dist)
        return torch.cat((R, T[..., None]), axis=-1)
    def cvt_cam_to_persp_cam_fov(self, wcam):
        R, T = cam2persp_cam_fov(wcam, tanfov=self.cfg.tanfov)
        return torch.cat((R, T[..., None]), axis=-1)
    def cvt_cam_to_persp_cam_fov_body(self, wcam):
        R, T = cam2persp_cam_fov_body(wcam, tanfov=self.cfg.tanfov)
        return torch.cat((R, T[..., None]), axis=-1)
    
    def _fill_invisible_hands(self, base_results, kp2d_side, id_share):
        """Plan Q5: a hand Sapiens2 does not see keeps the finger pose (HaMeR hand_pose) of the nearest frame
        where it is seen; with no such frame, HaMeR's mean pose over the clip. MANO shape is averaged over the
        frames where that hand is seen. Fingers stay frozen in the fit, as in the original EHM."""
        keys = list(base_results.keys())
        for side in ('left', 'right'):
            vis = np.array([kp2d_side.get(k) is not None and kp2d_side[k]['visible'][side] for k in keys])
            key = f'{side}_mano_coeffs'
            if vis.any():
                seen = np.nonzero(vis)[0]
                for i in np.nonzero(~vis)[0]:
                    j = seen[np.argmin(np.abs(seen - i))]
                    base_results[keys[i]][key]['hand_pose'] = np.array(base_results[keys[j]][key]['hand_pose'], copy=True)
                sk = f'{side}_mano_shape'
                if sk in id_share and len(id_share[sk]) == len(keys):
                    id_share[sk] = [id_share[sk][i] for i in seen]
            else:
                P = np.stack([np.asarray(base_results[k][key]['hand_pose']) for k in keys]).mean(0)
                U, _, Vt = np.linalg.svd(P)
                D = np.ones(U.shape[:-1]); D[..., -1] = np.sign(np.linalg.det(U @ Vt))
                P = (U * D[..., None, :]) @ Vt
                for k in keys:
                    base_results[k][key]['hand_pose'] = P.astype(np.asarray(base_results[k][key]['hand_pose']).dtype)
            log(f'kp2d {self.cfg.kp2d}: {side} hand seen in {int(vis.sum())}/{len(keys)} frames')

    def _apply_sapiens2(self, img_rgb, det_info, det_raw_info, union_box):
        """kp2d != dwpose: replace DWPose's hand (and body/feet) points by Sapiens2's, in DWPose's 134 layout."""
        from .modules.sapiens2.kp2d import to_dwpose134, hand_visible
        box = det_raw_info.get('bbox')
        if box is None or np.size(box) < 4:
            box = union_box
        if box is None:
            return det_info, det_raw_info
        g_k, g_s, g_raw = self.sapiens2(img_rgb, np.asarray(box, dtype=np.float64).reshape(-1)[:4])
        vis = hand_visible(g_s)
        k134, s134 = to_dwpose134(det_raw_info['keypoints'], det_raw_info['scores'], g_k, g_s, self.cfg.kp2d)
        for side, start in (('left', 92), ('right', 113)):
            if not vis[side]:
                s134[start:start + 21] = 0.0
        hands = k134[92:].copy(); hands[s134[92:] < 0.3] = -1
        self._last_sapiens2 = {'keypoints': g_k.astype(np.float32), 'scores': g_s.astype(np.float32), 'scores_raw': g_raw.astype(np.float32),
                               'visible': vis, 'dwpose_keypoints': np.asarray(det_raw_info['keypoints'], np.float32),
                               'dwpose_scores': np.asarray(det_raw_info['scores'], np.float32), 'bbox': np.asarray(box, np.float32).reshape(-1)[:4]}
        det_raw_info = dict(det_raw_info, keypoints=k134, scores=s134)
        det_info = dict(det_info, hands=np.stack([hands[:21], hands[21:]]))
        return det_info, det_raw_info

    def track_base(self, img_rgb, union_box=None, last_results=None):
        ret_images = {}
        base_results = {}
        mean_shape_results = {}

        ret_images[f'ori_image'] = img_rgb
        det_info, det_raw_info = self.dwpose_detector(img_rgb)
        self._last_sapiens2 = None
        if self.sapiens2 is not None:
            det_info, det_raw_info = self._apply_sapiens2(img_rgb, det_info, det_raw_info, union_box)
        if union_box is not None: det_info['bbox'] = union_box
        if det_info['bbox'] is None: 
            print("          Missing box")
            return None, None, None
        crop_info_hd = crop_image_by_bbox(img_rgb, det_info['bbox'], dsize=self.cfg.body_hd_size) 
        crop_info  = crop_image_by_bbox(img_rgb, det_info['bbox'],   dsize=self.cfg.body_crop_size) 
        base_results['body_crop'] = {'M_o2c': crop_info['M_o2c'], 'M_c2o': crop_info['M_c2o'], 
                                     'M_o2c-hd': crop_info_hd['M_o2c'], 'M_c2o-hd': crop_info_hd['M_c2o']}
        base_results['dwpose_raw'] = det_raw_info
        base_results['dwpose_rlt'] = {'keypoints': _transform_pts(det_raw_info['keypoints'], crop_info_hd['M_o2c']), 
                                      'scores': det_raw_info['scores'], 'faces': det_info['faces'], 'hands': det_info['hands']}
        img_crop = crop_info['img_crop']
        img_hd   = crop_info_hd['img_crop']
        ret_images['body_image'] = img_hd
        
        img_crop = image2tensor(img_crop).to(self.device).unsqueeze(0)
        img_hd = image2tensor(img_hd).to(self.device).unsqueeze(0)

        # matting related
        t_matting = self.matte(img_hd.contiguous(), 'alpha')
        ret_images['body_mask'] = (np.clip(t_matting.cpu().numpy(), 0, 1) * 255).round().astype(np.uint8)
        predict = t_matting.expand(3, -1, -1)
        matting_image = img_hd.clone()[0]
        background_rgb = 1.0
        background_rgb = matting_image.new_ones(matting_image.shape) * background_rgb
        matting_image = matting_image * predict + (1-predict) * background_rgb
        ret_images['body_matting'] =  np.transpose(np.clip(matting_image.cpu().numpy(), 0, 1) * 255,(1,2,0)).round().astype(np.uint8)
        img_hd = matting_image.unsqueeze(0)
        img_crop = torch.nn.functional.interpolate(img_hd, (224, 224))
        
        # body related
        coeff_param = self.pixie_encoder(img_crop, img_hd)['body']
        coeff_param = orginaze_body_pose(coeff_param)
        coeff_param['camera_RT_params'] = self.cvt_cam_to_persp_cam_fov_body(coeff_param['body_cam'])
        coeff_param = {k: v.cpu().numpy() for k, v in coeff_param.items()}
        base_results['smplx_coeffs'] = coeff_param
        mean_shape_results['smplx_shape'] = coeff_param['shape']

        # head related
        crop_info  = crop_image(img_rgb, det_info['faces'], dsize=self.cfg.head_crop_size, scale=1.75)
        if getattr(self.cfg, "back_view", False) and last_results is not None and not np.isfinite(crop_info['M_o2c']).all():
            # back view: DWPose face points can collapse and give a NaN head box; keep the previous frame's head crop
            M = last_results['head_crop']['M_o2c']
            crop_info = {'M_o2c': M, 'M_c2o': last_results['head_crop']['M_c2o'],
                         'img_crop': cv2.warpAffine(img_rgb, M[:2], (self.cfg.head_crop_size, self.cfg.head_crop_size))}
        base_results['head_crop'] = {'M_o2c': crop_info['M_o2c'], 'M_c2o': crop_info['M_c2o']}
        ret_images['head_image'] = crop_info['img_crop']
        
        lmk203 = self.landmark_runner.run(crop_info['img_crop'])['pts']
        t_img = crop_info['img_crop'].transpose((2, 0, 1)).astype(np.float32)
        lmk70 = self.lmk70_detector.run(t_img[None]/255.)['pts'] * 2
        lmk_mp = self.mp_detector.run(crop_info['img_crop'])['pts']
        
        if lmk203 is None or lmk_mp is None or lmk70 is None:
            if last_results is not None:
                base_results.update({'head_lmk_203': last_results['head_lmk_203'], 
                                     'head_lmk_70':  last_results['head_lmk_70'], 
                                     'head_lmk_mp':  last_results['head_lmk_mp']})
            elif getattr(self.cfg, "back_view", False):
                # back-view clip that starts with no visible face: neutral front-face landmarks as a placeholder
                # (the SMPL-X fit ignores the FLAME head on back frames; this only keeps the frame)
                with open(osp.join(osp.dirname(osp.dirname(osp.abspath(__file__))), 'assets', 'neutral_head_lmk.pkl'), 'rb') as f:
                    base_results.update(pickle.load(f))
            else:
                return None, None, None
        else:
            if len(lmk203.shape) == 3: lmk203 = lmk203[0]
            if len(lmk70.shape) == 3: lmk70 = lmk70[0]
            if len(lmk_mp.shape) == 3: lmk_mp = lmk_mp[0]

            base_results.update({'head_lmk_203': lmk203, 'head_lmk_70': lmk70, 'head_lmk_mp': lmk_mp})

        cropped_image = cv2.resize(crop_info['img_crop'], (self.cfg.teaser_input_size, self.cfg.teaser_input_size))
        cropped_image = np.transpose(cropped_image, (2,0,1))[None, ...] / 255.0
        coeff_param = self.teaser_encoder(cropped_image.astype(np.float32))
        coeff_param['camera_RT_params'] = self.cvt_cam_to_persp_cam_fov(torch.from_numpy(coeff_param['cam'])).numpy()
        base_results.update({'flame_coeffs': coeff_param})
        mean_shape_results['flame_shape'] = coeff_param['shape_params']

        # hand related
        all_hands_kps = det_info['hands']
        hand_kps_l = all_hands_kps[0]
        hand_kps_r = all_hands_kps[1]
        crop_info  = crop_image_by_bbox(img_rgb, parse_bbox_from_landmark_lite(hand_kps_l)['bbox'], 
                                        lmk=hand_kps_l, scale=1.3,
                                        dsize=self.cfg.hand_crop_size) 
        ret_images['left_hand_image'] = crop_info['img_crop']
        is_left = True
        t_img = cv2.flip(crop_info['img_crop'], 1) if is_left else crop_info['img_crop']
        cropped_image = np.transpose(t_img, (2,0,1))[None, ...] / 255.0
        coeff_param = self.hamer_encoder(cropped_image.astype(np.float32))
        coeff_param['camera_RT_params'] = self.cvt_cam_to_persp_cam_fov(torch.from_numpy(coeff_param['pred_cam'])).numpy()
        base_results.update({'left_mano_coeffs': coeff_param})
        base_results.update({'left_hand_crop': {'M_o2c': crop_info['M_o2c'], 'M_c2o': crop_info['M_c2o']}})
        mean_shape_results['left_mano_shape'] = coeff_param['betas']

        crop_info  = crop_image_by_bbox(img_rgb, parse_bbox_from_landmark_lite(hand_kps_r)['bbox'], 
                                        lmk=hand_kps_r, scale=1.3,
                                        dsize=self.cfg.hand_crop_size) 
        ret_images['right_hand_image'] = crop_info['img_crop']
        cropped_image = np.transpose(crop_info['img_crop'], (2,0,1))[None, ...] / 255.0
        coeff_param = self.hamer_encoder(cropped_image.astype(np.float32))
        coeff_param['camera_RT_params'] = self.cvt_cam_to_persp_cam_fov(torch.from_numpy(coeff_param['pred_cam'])).numpy()
        base_results.update({'right_mano_coeffs': coeff_param})
        base_results.update({'right_hand_crop': {'M_o2c': crop_info['M_o2c'], 'M_c2o': crop_info['M_c2o']}})
        mean_shape_results['right_mano_shape'] = coeff_param['betas']
        return ret_images, base_results, mean_shape_results

    def execute(self, args: ArgumentConfig):
        out_dir = args.output_dir
        log(str(get_machine_info()))
        self.args=args
        for video_idx, video_fp in enumerate(args.source_dir):
            video_name = self.get_video_name(video_fp, 1)
            saving_root = os.path.join(out_dir, video_name)
            out_video_fp=video_fp
            out_lmdb_dir = os.path.join(saving_root, 'img_lmdb')
            id_share_params_fp = osp.join(saving_root, 'id_share_params.pkl')
            base_track_fp = os.path.join(saving_root, 'base_tracking.pkl')
            skipped_flag = os.path.join(saving_root, f"skipped.txt")
            optim_track_fp_flame = os.path.join(saving_root, 'optim_tracking_flame.pkl')
            optim_track_fp_smplx = os.path.join(saving_root, 'optim_tracking_ehm.pkl')
            videos_info_path = os.path.join(saving_root, 'videos_info.json')
            os.makedirs(saving_root,exist_ok=True)
            os.makedirs(out_lmdb_dir,exist_ok=True)
            if os.path.exists(skipped_flag) :
                log("Exist skipping flag, Skipping!")
                continue
            if os.path.exists(optim_track_fp_smplx):
                log("Tracking results already esist !")
                if not args.save_vis_video: continue
            
            try:
                reader = imageio.get_reader(out_video_fp)
                num_frames = reader.count_frames()
                frame_interval=1
                if self.cfg.tracking_with_interval:
                    frame_interval=self.cfg.default_frame_interval
                    if num_frames//frame_interval>self.cfg.max_frames:
                        frame_interval=int(math.ceil(num_frames/self.cfg.max_frames))
                    elif num_frames//frame_interval<self.cfg.min_frames:
                        frame_interval=int(num_frames//self.cfg.min_frames)
                    if frame_interval<1:
                        log(f"[{video_idx:04d}/{len(args.source_dir)}] Skipping video file: {out_video_fp} because it has fewer than {self.cfg.min_frames} frames")
                        continue
                
                if not (self.cfg.check_skip_extraction and osp.exists(base_track_fp)):
                    log(f"[{video_idx:04d}/{len(args.source_dir)}] Processing video file: {out_video_fp}")
                    union_box = self.get_union_human_box_in_video(out_video_fp,frame_interval)
                    lmdb_engine = LMDBEngine(out_lmdb_dir, write=True)
                    base_results = {}
                    kp2d_side = {}
                    id_share_params_results = {}
                    with torch.no_grad():
                        last_results = None
                        img_idx = 0
                        for idx in tqdm(range(0,num_frames,frame_interval),desc='Extracting feature ...',total=num_frames//frame_interval):
                            img_rgb=reader.get_data(idx)
                            b_name = f'frame_{img_idx:06d}'
                            ret_images, ret_results, shape_results = self.track_base(img_rgb, union_box, last_results)
                            last_results = ret_results
                            if ret_results is None:
                                log(f"Skipping frame {idx} due to incomplete facial landmark extraction")
                                continue
                            if not args.not_check_hand:
                                if ret_results['dwpose_rlt']['scores'][-42:-21].mean()<self.cfg.check_hand_score or \
                                        ret_results['dwpose_rlt']['scores'][-21:].mean()<self.cfg.check_hand_score or \
                                ((ret_results['dwpose_rlt']['keypoints'][-42:-21]-ret_results['dwpose_rlt']['keypoints'][-21:])**2).mean()<self.cfg.check_hand_dist :
                                    
                                    log(f"Skipping frame {idx} due to due to missing left or right hand")
                                    continue
                            
                            # dump image to lmdb
                            for k, v in ret_images.items():
                                if len(v.shape) == 2: 
                                    v = v[:,:,None]
                                lmdb_engine.dump(f'{b_name}/{k}', payload=image2tensor(v, norm=False), type='image')
                            
                            del ret_results['flame_coeffs']['shape_params'] 
                            del ret_results['smplx_coeffs']['shape']
                            base_results[b_name] = ret_results
                            if self.sapiens2 is not None: kp2d_side[b_name] = self._last_sapiens2
                            
                            for k, v in shape_results.items():
                                if k not in id_share_params_results: id_share_params_results[k] = []
                                id_share_params_results[k].append(v)
                            img_idx+=1
                            
                    if img_idx<self.cfg.min_frames:
                        lmdb_engine.close()
                        log(f"Skipping {out_video_fp} due to insufficient valid frames (min required: {self.cfg.min_frames}, found: {img_idx})")
                        with open(skipped_flag, 'w') as f:
                            f.write(f"Skipping {out_video_fp} due to insufficient valid frames (min required: {self.cfg.min_frames}, found: {img_idx})")
                        continue
                        
                    if self.sapiens2 is not None:
                        self._fill_invisible_hands(base_results, kp2d_side, id_share_params_results)
                        write_dict_pkl(osp.join(saving_root, 'kp2d_sapiens2.pkl'), kp2d_side)
                    for k, v in id_share_params_results.items():
                        id_share_params_results[k] = np.array(v).mean(0)
                    write_dict_pkl(id_share_params_fp, id_share_params_results)
                    lmdb_engine.random_visualize(os.path.join(out_lmdb_dir, 'visualize.jpg'))
                    lmdb_engine.close()
                    write_dict_pkl(base_track_fp, base_results)
                    log(f'Prepare OK: ...{video_fp[-20:]} ==> {saving_root}')
                else:
                    base_results = load_dict_pkl(base_track_fp)
                    id_share_params_results= load_dict_pkl(id_share_params_fp)
                    kp2d_side = load_dict_pkl(osp.join(saving_root, 'kp2d_sapiens2.pkl')) if self.sapiens2 is not None else {}

                if args.save_images:
                    lmdb_engine = LMDBEngine(out_lmdb_dir, write=True)
                    image_save_dir = os.path.join(saving_root, 'images')
                    mask_save_dir = os.path.join(saving_root, 'masks')
                    if os.path.exists(image_save_dir): shutil.rmtree(image_save_dir)
                    if os.path.exists(mask_save_dir): shutil.rmtree(mask_save_dir)
                    os.makedirs(mask_save_dir, exist_ok=True)
                    os.makedirs(image_save_dir, exist_ok=True)
                    image_keys = sorted(list(base_results.keys()))
                    for key in image_keys:
                        body_image=lmdb_engine[f'{key}/body_image']/255.0
                        body_mask=lmdb_engine[f'{key}/body_mask']/255.0
                        body_image=torch.cat([body_image,body_mask.mean(dim=0,keepdim=True)],dim=0)
                        torchvision.utils.save_image(body_image, os.path.join(image_save_dir, f"{key.split('_')[-1]}.png"))
                        torchvision.utils.save_image(body_mask, os.path.join(mask_save_dir, f"{key.split('_')[-1]}.png"))
                    lmdb_engine.close()

                optimized_result = base_results
                if os.path.exists(optim_track_fp_flame):
                    optimized_result = load_dict_pkl(optim_track_fp_flame)
                    
                else:
                    lmdb_engine = LMDBEngine(out_lmdb_dir, write=True)
                    if self.cfg.fit_flame:
                        self.flame_opt.saving_root=saving_root
                        log(f"[{video_idx:04d}/{len(args.source_dir)}] Refining head parameters: {video_name}")
                        opt_flame_coeff,id_share_params_results = self.flame_opt.run(optimized_result,id_share_params_results,lmdb_engine,frame_interval)
                        for key in base_results.keys():
                            base_results[key]['flame_coeffs'] = opt_flame_coeff[key]
                        write_dict_pkl(optim_track_fp_flame, base_results)
                        optimized_result=base_results
                    lmdb_engine.close()
                
                if os.path.exists(optim_track_fp_smplx):
                    optimized_result = load_dict_pkl(optim_track_fp_smplx)
                else:
                    lmdb_engine = LMDBEngine(out_lmdb_dir, write=True)
                    if self.cfg.fit_ehm:
                        self.ehm_opt.saving_root=saving_root
                        log(f"[{video_idx:04d}/{len(args.source_dir)}] Refining ehm-smplx parameters: {video_name}")
                        self.ehm_opt.hand_vis = {k: v['visible'] for k, v in kp2d_side.items() if v is not None} if self.sapiens2 is not None else None
                        if self.sapiens2 is None and getattr(self.cfg, "hand3d_gate", False):
                            # a hand counts as seen if >=10 of its DWPose points score >=0.3 AND lie inside the frame
                            # (DWPose extrapolates hands just outside the frame with scores >0.3)
                            _cap = cv2.VideoCapture(out_video_fp); W, H = _cap.get(cv2.CAP_PROP_FRAME_WIDTH), _cap.get(cv2.CAP_PROP_FRAME_HEIGHT); _cap.release()
                            def _seen(v, a):
                                k = np.asarray(v["dwpose_raw"]["keypoints"])[a:a + 21]; s = np.asarray(v["dwpose_raw"]["scores"])[a:a + 21]
                                return bool(((s >= 0.3) & (k[:, 0] >= 0) & (k[:, 0] < W) & (k[:, 1] >= 0) & (k[:, 1] < H)).sum() >= 10)
                            self.ehm_opt.hand_vis = {k: {"left": _seen(v, 92), "right": _seen(v, 113)} for k, v in base_results.items()}
                            log(f"hand3d_gate: left seen {sum(x['left'] for x in self.ehm_opt.hand_vis.values())}, right seen {sum(x['right'] for x in self.ehm_opt.hand_vis.values())} of {len(base_results)}")
                        self.ehm_opt.free_legs = bool(getattr(self.cfg, "free_legs", False))
                        self.ehm_opt.back_frames = None
                        if getattr(self.cfg, "back_view", False):
                            # seen from behind: the left shoulder lies left of the right one in the image by >20% of the torso length
                            def _back(v):
                                k = np.asarray(v["dwpose_raw"]["keypoints"]); s = np.asarray(v["dwpose_raw"]["scores"])
                                if min(s[2], s[5], s[8], s[11]) < 0.3: return False
                                torso = np.linalg.norm(k[[2, 5]].mean(0) - k[[8, 11]].mean(0))
                                return bool(k[2, 0] - k[5, 0] > 0.2 * torso)
                            self.ehm_opt.back_frames = {k for k, v in base_results.items() if _back(v)}
                            if self.ehm_opt.hand_vis is None:
                                self.ehm_opt.hand_vis = {k: {"left": True, "right": True} for k in base_results}
                            for k in self.ehm_opt.back_frames:
                                self.ehm_opt.hand_vis[k] = {"left": False, "right": False}
                            log(f"back_view: {len(self.ehm_opt.back_frames)} of {len(base_results)} frames seen from behind")
                        # the SMPL-X fit overwrites id_share_params.pkl; keep its input so a refit starts from the same state
                        prefit_fp = osp.join(saving_root, 'id_share_params_prefit.pkl')
                        if osp.exists(prefit_fp):
                            id_share_params_results = load_dict_pkl(prefit_fp)
                        else:
                            write_dict_pkl(prefit_fp, id_share_params_results)
                        self.ehm_opt.kp_fit = {}
                        opt_smplx_coeff,id_share_params_results = self.ehm_opt.run(optimized_result,id_share_params_results,lmdb_engine,frame_interval)
                        write_dict_pkl(osp.join(saving_root, "kp_fit.pkl"), self.ehm_opt.kp_fit)
                        if self.ehm_opt.back_frames is not None: log(f"back_view: init turned 180 deg on {getattr(self.ehm_opt, 'n_flipped', 0)} frames")
                        for key in base_results.keys():
                            optimized_result[key]['smplx_coeffs'] = opt_smplx_coeff[key]
                            del optimized_result[key]['left_mano_coeffs']['betas']
                            del optimized_result[key]['right_mano_coeffs']['betas']
                        write_dict_pkl(optim_track_fp_smplx, optimized_result)
                        write_dict_pkl(id_share_params_fp, id_share_params_results)
                    lmdb_engine.close()
                
                frames_key=list(optimized_result.keys())
                videos_info={video_name:{"frames_num":len(frames_key),"frames_keys":frames_key}}
                with open(videos_info_path, 'w', encoding='utf-8') as json_file:
                    json.dump(videos_info, json_file, ensure_ascii=False, indent=4)
                if args.save_vis_video:
                    track_video_fp = os.path.join(saving_root, 'viz_tracking.mp4')
                    if not os.path.exists(track_video_fp):
                        lmdb_engine = LMDBEngine(out_lmdb_dir, write=True)
                        all_images = []
                        device = self.cfg.device
                        cameras_kwargs = self.ehm_opt.build_cameras_kwargs(1,self.ehm_opt.body_focal_length)
                    
                        with torch.no_grad():
                            lights=PointLights(device=self.device, location=[[0.0, -1.0, -100.0]])
                            for idx, image_key in tqdm(enumerate(optimized_result.keys()), desc='Saving visualized results', total=len(optimized_result)):
                                t_flame_coeffs,t_smplx_coeffs,t_left_mano_coeffs,t_right_mano_coeffs=self.convert_traking_params(optimized_result,id_share_params_results,image_key,device)
                                ret_body = self.ehm_opt.ehm(t_smplx_coeffs, t_flame_coeffs)
                                xx=ret_body['vertices']
                                camera_RT_params=torch.tensor(optimized_result[image_key]['smplx_coeffs']['camera_RT_params']).to(device)
                                R, T = camera_RT_params.split([3, 1], dim=-1)
                                T = T.squeeze(-1)
                                R,T=R[None],T[None]
                                cameras = GS_Camera(R=R,T=T,**cameras_kwargs).to(device)
                                proj_joints   = cameras.transform_points_screen(ret_body['joints'], R=R, T=T)
                                pred_kps2d = smplx_joints_to_dwpose(proj_joints)[0][..., :2]
                                gt_lmk_2d=optimized_result[image_key]['dwpose_rlt']['keypoints']
                                rendered_img = self.body_renderer.render_mesh(xx,cameras,lights=lights,smplx2flame_ind=self.ehm_opt.ehm.smplx.smplx2flame_ind)
                                t_img  = (rendered_img[:,:3].cpu().numpy()).clip(0, 255).astype(np.uint8)[0].transpose(1,2,0)
                                if args.save_visual_render:
                                    os.makedirs(os.path.join(saving_root, 'mesh_rendered'), exist_ok=True)
                                    rendered_img=rendered_img.cpu().numpy().clip(0, 255).astype(np.uint8)[0].transpose(1,2,0)
                                    img_ = Image.fromarray(rendered_img)
                                    img_.save(os.path.join(saving_root, 'mesh_rendered',f"{str(idx).zfill(5)}.png"))
                                img_inp = lmdb_engine[f'{image_key}/body_image'].numpy().transpose(1,2,0)
                                img_bld = cv2.addWeighted(img_inp, 0.5, t_img, 0.5, 1)
                                img_ret = cv2.hconcat([img_inp, t_img, img_bld])
                                # Draw predicted keypoints in red
                                for kp in pred_kps2d[0].cpu().numpy():
                                    x, y = int(kp[0]), int(kp[1])
                                    cv2.circle(img_bld, (x,y), 3, (0,0,255), -1)
                                    
                                # Draw ground truth keypoints in green 
                                for kp in gt_lmk_2d:
                                    x, y = int(kp[0]), int(kp[1])
                                    cv2.circle(img_bld, (x,y), 3, (0,255,0), -1)
                                all_images.append(img_ret)
                        lmdb_engine.random_visualize(os.path.join(out_lmdb_dir, 'visualize.jpg'))
                        lmdb_engine.close()
                        images2video(all_images, track_video_fp, fps=30)
                    log(f'Tacking results is saved {video_name[-20:]} ==> {track_video_fp}')
                    
            except Exception as e:
                log(f"Skipping {out_video_fp} due to error {e}")
                import traceback
                log(f"Traceback:{traceback.format_exc()}")
                skipped_flag = os.path.join(saving_root, f"skipped.txt")
                if os.path.isdir(skipped_flag):
                    try:
                        shutil.rmtree(skipped_flag)
                        print(f"Folder {skipped_flag} has been deleted.")
                    except Exception as e:
                        print(f"Failed to delete folder {skipped_flag}: {e}")
                try:
                    with open(skipped_flag, 'w') as f:
                        f.write(f"Skipping {out_video_fp} due to error:\n {e}")
                        f.write(f"\nTraceback:\n{traceback.format_exc()}")
                except:
                    pass
                
                try: 
                    lmdb_engine.close()
                except:
                    pass
                continue
            
    def convert_traking_params(self,optimized_result,id_share_params_results,image_key,device):
        t_flame_coeffs = {k:torch.from_numpy(v)[None].to(device) for k, v in optimized_result[image_key]['flame_coeffs'].items()}
        t_smplx_coeffs = {k:torch.from_numpy(v)[None].to(device) for k, v in optimized_result[image_key]['smplx_coeffs'].items()}
        t_left_mano_coeffs = {k:torch.from_numpy(v).to(device) for k, v in optimized_result[image_key]['left_mano_coeffs'].items()}
        t_right_mano_coeffs = {k:torch.from_numpy(v).to(device) for k, v in optimized_result[image_key]['right_mano_coeffs'].items()}
        t_smplx_coeffs["shape"],t_flame_coeffs["shape_params"]=torch.from_numpy(id_share_params_results["smplx_shape"]).to(device),torch.from_numpy(id_share_params_results["flame_shape"]).to(device)
        t_smplx_coeffs["joints_offset"]=torch.from_numpy(id_share_params_results["joints_offset"]).to(device)
        t_smplx_coeffs["head_scale"]=torch.from_numpy(id_share_params_results["head_scale"]).to(device)
        t_smplx_coeffs["hand_scale"]=torch.from_numpy(id_share_params_results["hand_scale"]).to(device)
        t_left_mano_coeffs["betas"],t_right_mano_coeffs["betas"]=torch.from_numpy(id_share_params_results["left_mano_shape"]).to(device),torch.from_numpy(id_share_params_results["right_mano_shape"]).to(device)
        return t_flame_coeffs,t_smplx_coeffs,t_left_mano_coeffs,t_right_mano_coeffs

    def del_extra_params_values(optim_frame_params):
        del optim_frame_params['body_crop']
        del optim_frame_params['dwpose_raw']
        del optim_frame_params['dwpose_rlt']
        del optim_frame_params['head_crop']
        del optim_frame_params['head_lmk_203']
        del optim_frame_params['head_lmk_70']
        del optim_frame_params['head_lmk_mp']
        del optim_frame_params['left_hand_crop']
        del optim_frame_params['right_hand_crop']
        return optim_frame_params