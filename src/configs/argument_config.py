import os.path as osp
from dataclasses import dataclass,field
import tyro
from typing_extensions import Annotated
from .base_config import PrintableConfig
from typing import List

@dataclass(repr=False)
class ArgumentConfig(PrintableConfig):
    ########## input arguments ##########
    #source_dir: Annotated[str, tyro.conf.arg(aliases=["-s"])] ='assets/videos'         
    output_dir: Annotated[str, tyro.conf.arg(aliases=["-o"])] = 'outputs/test_data/'    # path to driving video or template (.pkl format)

    save_vis_video: bool = False
    tracking_with_interval : bool =False
    save_images: bool = False
    save_visual_render: bool = False
    check_hand_score: float = 0.7
    not_check_hand: bool = False
    kp2d: str = "dwpose"  # 2D keypoints for body/hands: dwpose (original) | sapiens2_hands | sapiens2 (body+feet+hands)
    hand3d_gate: bool = False  # dwpose mode: drop the HaMeR 3D hand term on frames where DWPose has <10 hand points >=0.3 inside the frame (sapiens2 modes always gate)
    free_legs: bool = False  # drop the zero-pose priors on legs and spine in the SMPL-X fit and use knee/ankle/foot points from score 0.5 (not 0.87) (full-body clips)
    back_view: bool = False  # frames whose DWPose shoulders are in back-view order: body 2D points only (no FLAME head / HaMeR / face and hand 2D), init turned to match
    
    visible_gpus: Annotated[str, tyro.conf.arg(aliases=["-v"])] = '0,'        # visible gpus, separated by `,`, e.g. 0, 1
    part_lst: Annotated[str, tyro.conf.arg(aliases=["-p"])] = 'nan'           # starts and ends for subprocessing, e.g. 20,40, default: None
    n_divide: Annotated[str, tyro.conf.arg(aliases=["-n"])] = 8               # max divide number
    in_root: Annotated[str, tyro.conf.arg(aliases=["-i"])]  = 'assets/videos' # the input video file paths
    more_in_root: Annotated[List[str], tyro.conf.arg(aliases=["-m"])] = field(default_factory=list)