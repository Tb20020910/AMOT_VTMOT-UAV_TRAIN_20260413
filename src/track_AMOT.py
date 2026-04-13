# from __future__ import absolute_import
# from __future__ import division
# from __future__ import print_function
#
# from numpy.core._multiarray_umath import ndarray
# import _init_paths
# import os
# import os.path as osp
# import cv2
# import logging
# import motmetrics as mm
# import numpy as np
# import torch
#
# from collections import defaultdict
# from lib.tracker.multitracker import MCJDETracker
# from lib.tracking_utils import visualization as vis
# from lib.tracking_utils.log import logger
# from lib.tracking_utils.timer import Timer
# from lib.tracking_utils.evaluation import Evaluator
# import lib.datasets.dataset.jde as datasets
#
# from lib.tracking_utils.utils import mkdir_if_missing
# from lib.opts import opts
#
# def write_results_dict(file_name, results_dict, data_type, num_classes=10):
#     if data_type == 'mot':
#         save_format = '{frame},{id},{x1},{y1},{w},{h},{score}, {cls_id},-1, -1\n'
#     else:
#         raise ValueError(data_type)
#     with open(file_name, 'w') as f:
#         for cls_id in range(num_classes):
#             if cls_id == 1 or cls_id == 2 or cls_id == 6 or cls_id == 7 or cls_id == 9:
#                 continue
#             cls_results = results_dict[cls_id]
#             for frame_id, tlwhs, track_ids, scores in cls_results:
#                 for tlwh, track_id, score in zip(tlwhs, track_ids, scores):
#                     if track_id < 0:
#                         continue
#                     x1, y1, w, h = tlwh
#                     re_cls_id = cls_id + 1
#                     line = save_format.format(frame=frame_id,
#                                               id=track_id,
#                                               x1=x1, y1=y1, w=w, h=h,
#                                               score=score,
#                                               cls_id=re_cls_id)
#                     f.write(line)
#     logger.info('save results to {}'.format(file_name))
#
# def eval_seq(opt,
#              data_loader,
#              data_type,
#              result_f_name,
#              save_dir=None,
#              show_image=True,
#              frame_rate=30):
#     if save_dir:
#         mkdir_if_missing(save_dir)
#     tracker = MCJDETracker(opt, frame_rate)
#     timer = Timer()
#     results_dict = defaultdict(list)
#     frame_id = 0
#     for path, img, img0 in data_loader:
#         if frame_id % 30 == 0 and frame_id != 0:
#             logger.info('Processing frame {} ({:.2f} fps)'.format(frame_id, 1.0 / max(1e-5, timer.average_time)))
#         frame_id += 1
#
#
#         blob = torch.from_numpy(img).unsqueeze(0).to(opt.device)
#         timer.tic()
#         online_targets_dict = tracker.update_tracking(blob, img0)
#         timer.toc()
#         online_tlwhs_dict = defaultdict(list)
#         online_ids_dict = defaultdict(list)
#         online_scores_dict = defaultdict(list)
#         for cls_id in range(opt.num_classes):
#             online_targets = online_targets_dict[cls_id]
#             for track in online_targets:
#                 tlwh = track.curr_tlwh
#                 t_id = track.track_id
#                 score = track.score
#                 if tlwh[2] * tlwh[3] > opt.min_box_area:
#                     online_tlwhs_dict[cls_id].append(tlwh)
#                     online_ids_dict[cls_id].append(t_id)
#                     online_scores_dict[cls_id].append(score)
#         for cls_id in range(opt.num_classes):
#             results_dict[cls_id].append((frame_id,
#                                          online_tlwhs_dict[cls_id],
#                                          online_ids_dict[cls_id],
#                                          online_scores_dict[cls_id]))
#         if show_image or save_dir is not None:
#             if frame_id > 0:
#                 online_im: ndarray = vis.plot_tracks(image=img0,
#                                                      tlwhs_dict=online_tlwhs_dict,
#                                                      obj_ids_dict=online_ids_dict,
#                                                      num_classes=opt.num_classes,
#                                                      scores=online_scores_dict,
#                                                      frame_id=frame_id,
#                                                      fps=1.0 / timer.average_time)
#         if frame_id > 0:
#             if show_image:
#                 cv2.imshow('online_im', online_im)
#             if save_dir is not None:
#                 cv2.imwrite(os.path.join(save_dir, '{:05d}.jpg'.format(frame_id)), online_im)
#     write_results_dict(result_f_name, results_dict, data_type)
#     return frame_id, timer.average_time, timer.calls
#
# def main(opt,
#          data_root='',
#          seqs=('',),
#          exp_name='',
#          save_images=False,
#          save_videos=False,
#          show_image=True):
#     logger.setLevel(logging.INFO)
#     result_root = os.path.join(data_root, '..', 'results', exp_name)
#     mkdir_if_missing(result_root)
#     data_type = 'mot'
#     accs = []
#     n_frame = 0
#     timer_avgs, timer_calls = [], []
#     for seq in seqs:
#         output_dir = os.path.join(
#             data_root, '..', 'outputs', exp_name, seq) if save_images or save_videos else None
#         logger.info('start seq: {}'.format(seq))
#         dataloader = datasets.LoadImages(
#             osp.join(data_root, seq), opt.img_size)
#         result_filename = os.path.join(result_root, '{}.txt'.format(seq))
#         frame_rate = 30
#         nf, ta, tc = eval_seq(opt, dataloader, data_type, result_filename,
#                               save_dir=output_dir, show_image=show_image, frame_rate=frame_rate)
#         n_frame += nf
#         timer_avgs.append(ta)
#         timer_calls.append(tc)
#         logger.info('Evaluate seq: {}'.format(seq))
#         evaluator = Evaluator(data_root, seq, data_type)
#         accs.append(evaluator.eval_file(result_filename))
#     timer_avgs = np.asarray(timer_avgs)
#     timer_calls = np.asarray(timer_calls)
#     all_time = np.dot(timer_avgs, timer_calls)
#     avg_time = all_time / np.sum(timer_calls)
#     logger.info('Time elapsed: {:.2f} seconds, FPS: {:.2f}'.format(
#         all_time, 1.0 / avg_time))
#     metrics = mm.metrics.motchallenge_metrics
#     mh = mm.metrics.create()
#     summary = Evaluator.get_summary(accs, seqs, metrics)
#     strsummary = mm.io.render_summary(
#         summary,
#         formatters=mh.formatters,
#         namemap=mm.io.motchallenge_metric_names
#     )
#     print(strsummary)
#     Evaluator.save_summary(summary, os.path.join(
#         result_root, 'summary_{}.xlsx'.format(exp_name)))
#
#
# if __name__ == '__main__':
#     os.environ['CUDA_VISIBLE_DEVICES'] = '0'
#     opt = opts().init()
#
#     if opt.test_visdrone:
#         seqs_str = '''uav0000009_03358_v
#                       uav0000073_00600_v
#                       uav0000073_04464_v
#                       uav0000077_00720_v
#                       uav0000088_00290_v
#                       uav0000119_02301_v
#                       uav0000120_04775_v
#                       uav0000161_00000_v
#                       uav0000188_00000_v
#                       uav0000201_00000_v
#                       uav0000249_00001_v
#                       uav0000249_02688_v
#                       uav0000297_00000_v
#                       uav0000297_02761_v
#                       uav0000306_00230_v
#                       uav0000355_00001_v
#                       uav0000370_00001_v
#                       '''
#     data_root = os.path.join(opt.data_dir, 'VisDrone2019/test_dev/sequences')
#     seqs = [seq.strip() for seq in seqs_str.split()]
#     print(opt.save_dir_result)
#     opt.device = 'cuda:0'
#     main(opt,
#          data_root=data_root,
#          seqs=seqs,
#          exp_name= 'save_name',
#          show_image=False,
#          save_images=True,
#          save_videos=False)

import os
import os.path as osp
import cv2
import logging
import argparse
import numpy as np
import torch
import time
import sys
from collections import defaultdict

# 导入项目内的核心模块
from lib.opts import opts
from lib.datasets.dataset.jde import LoadImages
from lib.tracker.multitracker import MCJDETracker


# =========================================================
# 基础工具函数
# =========================================================

def mkdir_if_missing(d):
    if not os.path.exists(d):
        os.makedirs(d)


class Timer(object):
    def __init__(self):
        self.total_time = 0.
        self.calls = 0
        self.start_time = 0.
        self.diff = 0.
        self.average_time = 0.

    def tic(self):
        self.start_time = time.time()

    def toc(self, average=True):
        self.diff = time.time() - self.start_time
        self.total_time += self.diff
        self.calls += 1
        self.average_time = self.total_time / self.calls
        return self.average_time if average else self.diff


logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s]: %(message)s')
logger = logging.getLogger('AMOT_SingleModal')


# =========================================================
# 追踪逻辑 (已改为单模态)
# =========================================================

def eval_seq(opt, data_loader, data_type, result_f_name, save_dir=None, frame_rate=30):
    if save_dir:
        mkdir_if_missing(save_dir)

    # 初始化追踪器
    tracker = MCJDETracker(opt, frame_rate)
    timer = Timer()
    results_dict = defaultdict(list)
    frame_id = 0

    for path, img_vis, img0 in data_loader:
        if frame_id % 30 == 0 and frame_id != 0:
            logger.info('Processing frame {} ({:.2f} fps)'.format(frame_id, 1.0 / max(1e-5, timer.average_time)))
        frame_id += 1

        # 1. 准备可见光 Tensor
        blob_vis = torch.from_numpy(img_vis).unsqueeze(0).to(opt.device)

        # --- 单模态修改点：不再读取和处理红外图像 ---

        timer.tic()
        # --- 单模态修改点：update_tracking 仅传入可见光 blob 和原始图像 ---
        # 确保你的 multitracker.py 中的 update_tracking 定义为 def update_tracking(self, blob, img0)
        online_targets_dict = tracker.update_tracking(blob_vis, img0)
        timer.toc()

        # 收集结果
        for cls_id in range(opt.num_classes):
            online_targets = online_targets_dict[cls_id]
            online_tlwhs = []
            online_ids = []
            online_scores = []
            for track in online_targets:
                tlwh = track.curr_tlwh
                if tlwh[2] * tlwh[3] > opt.min_box_area:
                    online_tlwhs.append(tlwh)
                    online_ids.append(track.track_id)
                    online_scores.append(track.score)
            results_dict[cls_id].append((frame_id, online_tlwhs, online_ids, online_scores))

    # 保存结果
    write_results_dict(result_f_name, results_dict, data_type)
    return frame_id, timer.average_time, timer.calls


def write_results_dict(file_name, results_dict, data_type, num_classes=10):
    save_format = '{frame},{id},{x1},{y1},{w},{h},{score},{cls_id},-1,-1\n'
    with open(file_name, 'w') as f:
        for cls_id in range(num_classes):
            # 这里的类别过滤保持你原始代码的逻辑
            if cls_id in [1, 2, 6, 7, 9]: continue
            cls_results = results_dict[cls_id]
            for frame_id, tlwhs, track_ids, scores in cls_results:
                for tlwh, track_id, score in zip(tlwhs, track_ids, scores):
                    if track_id < 0: continue
                    x1, y1, w, h = tlwh
                    f.write(save_format.format(frame=frame_id, id=track_id, x1=x1, y1=y1, w=w, h=h, score=score,
                                               cls_id=cls_id + 1))


def main(opt, data_root, seqs, exp_name):
    result_root = os.path.abspath(os.path.join(os.getcwd(), '..', 'results', exp_name))
    mkdir_if_missing(result_root)

    for seq in seqs:
        seq_dir = osp.join(data_root, seq)
        # 只关注 visible 文件夹
        img_dir = osp.join(seq_dir, 'visible')

        if not osp.exists(img_dir):
            logger.warning(f"Skip {seq}: 'visible' folder not found.")
            continue

        result_filename = os.path.join(result_root, f'{seq}.txt')
        logger.info(f'Start processing sequence: {seq}')
        try:
            dataloader = LoadImages(img_dir, opt.img_size)
            eval_seq(opt, dataloader, 'mot', result_filename)
        except Exception as e:
            logger.error(f'Sequence {seq} failed: {e}')
            import traceback
            traceback.print_exc()


if __name__ == '__main__':
    # 初始化参数
    opt = opts().init()

    # 显卡处理逻辑
    if torch.cuda.is_available():
        opt.device = torch.device('cuda')
    else:
        opt.device = torch.device('cpu')
        logger.info("Using CPU for inference.")

    # 路径配置
    opt.load_model = '/home/lex/TB/AMOT-main/AMOT-main/weights/visdrone.pth'.strip()
    my_data_root = '/home/lex/TB/VTMOT-UAV/test'

    # 获取待测序列列表
    if os.path.exists(my_data_root):
        my_seqs = sorted([s for s in os.listdir(my_data_root) if os.path.isdir(os.path.join(my_data_root, s))])
        main(opt, data_root=my_data_root, seqs=my_seqs, exp_name='visible_only_test')
    else:
        logger.error(f"Data root not found: {my_data_root}")