# DexYCB Toolkit
# Copyright (C) 2021 NVIDIA Corporation
# Licensed under the GNU General Public License v3.0 [see LICENSE for details]

"""HPE evaluator."""

import os
import sys
import time
import numpy as np
import pickle

from tabulate import tabulate
import torch
from tqdm import tqdm
import trimesh

from dex_ycb_toolkit.factory import get_dataset
from dex_ycb_toolkit.logging import get_logger

freihand_root = os.path.join(os.path.dirname(__file__), "..", "freihand")
sys.path.append(freihand_root)

from utils.eval_util import EvalUtil
from eval import align_w_scale, curve, createHTML

_AUC_VAL_MIN = 0.0
_AUC_VAL_MAX = 50.0
_AUC_STEPS = 100

from scipy.spatial import ConvexHull

def is_point_inside_hull(point, hull, hull_points):
    
    new_points = np.vstack((hull_points, point))  # 添加点
    new_hull = ConvexHull(new_points)
    return np.array_equal(hull.vertices, new_hull.vertices)

# 计算被遮挡的手部关节比例
def calculate_occlusion_ratio(hand_joints_3d, object_landmarks_3d, K):
    # 投影到2D平面
    hand_joints_2d = project_points(hand_joints_3d, K)
    object_landmarks_2d = project_points(object_landmarks_3d, K)

    hull = ConvexHull(object_landmarks_2d)

    # 检查是否遮挡
    occluded_count = 0
    for hand_joint, hand_joint_3d in zip(hand_joints_2d, hand_joints_3d):
        if is_point_inside_hull(hand_joint, hull, object_landmarks_2d):
            distances = (object_landmarks_2d[:, 0] - hand_joint[0])**2 + (object_landmarks_2d[:, 1] - hand_joint[1])**2
            # 找到最近的 landmark 索引
            closest_landmark_idx = np.argmin(distances)
            closest_landmark_3d = object_landmarks_3d[closest_landmark_idx]

            # 进一步检查最近点的 z 轴深度
            if hand_joint_3d[2] > closest_landmark_3d[2]:
                occluded_count += 1

    # 计算被遮挡比例
    occlusion_ratio = occluded_count / len(hand_joints_3d)
    
    return occlusion_ratio, hand_joints_2d, object_landmarks_2d, occluded_count

def project_points(points_3d, K):

    # 使用内参矩阵进行投影
    projected = K @ points_3d.T  # 矩阵乘法，结果是 (3, N)

    # 归一化到齐次坐标
    projected /= projected[2, :]  # 只需要对每个点的 z 进行归一化

    # 返回 x, y 坐标
    return projected[:2, :].T  # 转置为 (N, 2)

from PIL import Image, ImageDraw

def draw_points_on_image(image_path, hand_joints_2d, object_landmarks_2d, occluded_count):
    # 打开图像
    image = Image.open(image_path)
    draw = ImageDraw.Draw(image)

    # 定义颜色
    hand_color = 'blue'      # 手部关节颜色
    object_color = 'green'   # 物体标志颜色

    # 绘制物体标志
    for point in object_landmarks_2d:
        x, y = point
        draw.ellipse((x-2, y-2, x+2, y+2), fill=object_color)
      
    # 绘制手部关节
    for point in hand_joints_2d:
        x, y = point
        draw.ellipse((x-2, y-2, x+2, y+2), fill=hand_color)

    # 在图像上添加遮挡计数
    text = f'Occluded Count: {occluded_count}'
    draw.text((10, 10), text, fill='white')  # 在左上角显示计数

    # 显示或保存图像
    # image.show()  # 显示图像
    image.save('output_image.png')  # 保存图像（可选）

def batch_compute_similarity_transform_torch(S1, S2):
    '''
    Computes a similarity transform (sR, t) that takes
    a set of 3D points S1 (3 x N) closest to a set of 3D points S2,
    where R is an 3x3 rotation matrix, t 3x1 translation, s scale.
    i.e. solves the orthogonal Procrutes problem.
    '''
    transposed = False
    if S1.shape[0] != 3 and S1.shape[0] != 2:
        S1 = S1.permute(0,2,1)
        S2 = S2.permute(0,2,1)
        transposed = True
    assert(S2.shape[1] == S1.shape[1])

    # 1. Remove mean.
    mu1 = S1.mean(axis=-1, keepdims=True)
    mu2 = S2.mean(axis=-1, keepdims=True)

    X1 = S1 - mu1
    X2 = S2 - mu2

    # 2. Compute variance of X1 used for scale.
    var1 = torch.sum(X1**2, dim=1).sum(dim=1)

    # 3. The outer product of X1 and X2.
    K = X1.bmm(X2.permute(0,2,1))

    # 4. Solution that Maximizes trace(R'K) is R=U*V', where U, V are
    # singular vectors of K.
    U, s, V = torch.svd(K)

    # Construct Z that fixes the orientation of R to get det(R)=1.
    Z = torch.eye(U.shape[1], device=S1.device).unsqueeze(0)
    Z = Z.repeat(U.shape[0],1,1)
    Z[:,-1, -1] *= torch.sign(torch.det(U.bmm(V.permute(0,2,1))))

    # Construct R.
    R = V.bmm(Z.bmm(U.permute(0,2,1)))

    # 5. Recover scale.
    scale = torch.cat([torch.trace(x).unsqueeze(0) for x in R.bmm(K)]) / var1

    # 6. Recover translation.
    t = mu2 - (scale.unsqueeze(-1).unsqueeze(-1) * (R.bmm(mu1)))

    # 7. Error:
    S1_hat = scale.unsqueeze(-1).unsqueeze(-1) * R.bmm(S1) + t

    if transposed:
        S1_hat = S1_hat.permute(0,2,1)

    return S1_hat

class HPEEvaluator():
  """HPE evaluator."""

  def __init__(self, name):
    """Constructor.

    Args:
      name: Dataset name. E.g., 's0_test'.
    """
    self._name = name

    self._dataset = get_dataset(self._name)

    self._out_dir = os.path.join(os.path.dirname(__file__), "..", "results")

    self._anno_file = os.path.join(self._out_dir,
                                   "anno_hpe_{}.pkl".format(self._name))

    if os.path.isfile(self._anno_file):
      print('Found HPE annotation file.')
    else:
      print('Cannot find HPE annotation file.')
      self._generate_anno_file()

    self._anno = self._load_anno_file()

  def _generate_anno_file(self):
    """Generates the annotation file."""
    print('Generating HPE annotation file')
    s = time.time()

    joint_3d_gt = {}
    occ_ratio_all = {}

    obj_mesh_dict = {k: trimesh.load(v) for k, v in self._dataset.obj_file.items()}

    for i in tqdm(range(len(self._dataset))):
      if (i + 1) in np.floor(np.linspace(0, len(self._dataset), 11))[1:]:
        print('{:3.0f}%  {:6d}/{:6d}'.format(100 * i / len(self._dataset), i,
                                             len(self._dataset)))

      sample = self._dataset[i]

      label = np.load(sample['label_file'])
      joint_3d = label['joint_3d'].reshape(21, 3)

      if np.all(joint_3d == -1):
        continue
      # print(sample['color_file'])

      fx = sample["intrinsics"]["fx"]
      fy = sample["intrinsics"]["fy"]
      cx = sample["intrinsics"]["ppx"]
      cy = sample["intrinsics"]["ppy"]
      K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
      
      obj_idx = sample["ycb_grasp_ind"]
      obj_mesh = obj_mesh_dict[sample["ycb_ids"][obj_idx]]
      obj_pose = label["pose_y"][obj_idx]
      obj_vertices = np.array(obj_mesh.vertices)
      obj_vertices = (obj_pose[:, :3] @ obj_vertices.T + obj_pose[:, 3:]).T
      # obj_vertices_proj = obj_vertices @ K.T
      # obj_vertices_proj[:, :2] /= obj_vertices_proj[:, 2:]
      # obj_vertices_proj = obj_vertices_proj[:, :2]
      # min_x, min_y = obj_vertices_proj.min(0)
      # max_x, max_y = obj_vertices_proj.max(0)
      # obj_p2d = [
      #     [min_x, min_y],
      #     [min_x, max_y],
      #     [max_x, min_y],
      #     [max_x, max_y],
      # ]
      # p2d_list.append(obj_p2d)
      
      occ_ratio, hand_joints_2d, object_landmarks_2d, occluded_count = calculate_occlusion_ratio(joint_3d, obj_vertices, K)
      # draw_points_on_image(sample['color_file'], hand_joints_2d, object_landmarks_2d, occluded_count)
      # print(occ_ratio)

      joint_3d *= 1000

      joint_3d_gt[i] = joint_3d
      occ_ratio_all[i] = occ_ratio

    print('# total samples: {:6d}'.format(len(self._dataset)))
    print('# valid samples: {:6d}'.format(len(joint_3d_gt)))

    anno = {
        'joint_3d': joint_3d_gt,
        'occ_ratio': occ_ratio_all
    }
    with open(self._anno_file, 'wb') as f:
      pickle.dump(anno, f)

    e = time.time()
    print('time: {:7.2f}'.format(e - s))

  def _load_anno_file(self):
    """Loads the annotation file.

    Returns:
      A dictionary holding the loaded annotation.
    """
    with open(self._anno_file, 'rb') as f:
      anno = pickle.load(f)

    anno['joint_3d'] = {
        k: v.astype(np.float64) for k, v in anno['joint_3d'].items()
    }

    return anno

  def _load_results(self, res_file):
    """Loads results from a result file.

    Args:
      res_file: Path to the result file.

    Returns:
      A dictionary holding the loaded results.

    Raises:
      ValueError: If a line in the result file does not have 64 comma-seperated
        elements.
    """
    results = {}
    with open(res_file, 'r') as f:
      for line in f:
        elems = line.split(' ')[:-1]
        if len(elems) != 64:
          print(elems)
          raise ValueError(
              'a line does not have 64 comma-seperated elements: {}'.format(
                  line))
        image_id = int(elems[0])
        joint_3d = np.array(elems[1:], dtype=np.float64).reshape(21, 3)
        results[image_id] = joint_3d
    return results

  def evaluate(self, res_file, out_dir=None, subset=None):
    """Evaluates HPE metrics given a result file.

    Args:
      res_file: Path to the result file.
      out_dir: Path to the output directory.

    Returns:
      A dictionary holding the results.
    """
    if out_dir is None:
      out_dir = self._out_dir

    res_name = os.path.splitext(os.path.basename(res_file))[0]
    log_file = os.path.join(out_dir,
                            "hpe_eval_{}_{}.log".format(self._name, res_name))
    logger = get_logger(log_file)

    res = self._load_results(res_file)

    logger.info('Running evaluation')

    joint_3d_gt = self._anno['joint_3d']
    occ_ratio_all = self._anno['occ_ratio']

    for occ_group in [[-1.0,2.0], [0.50, 0.75], [0.75, 1.00]]:
      occ_min, occ_max = occ_group

      eval_util_ab = EvalUtil()
      eval_util_rr = EvalUtil()
      eval_util_pa = EvalUtil()

      for i, kpt_gt in tqdm(joint_3d_gt.items()):
        if not subset is None:
           if i >= subset:
              break
        if (occ_ratio_all[i] > occ_min and occ_ratio_all[i] <= occ_max):
          if not i in res:
             continue
          assert i in res, "missing image id in result file: {}".format(i)
          vis = np.ones_like(kpt_gt[:, 0])
          kpt_pred = res[i]

          eval_util_ab.feed(kpt_gt, vis, kpt_pred)
          eval_util_rr.feed(kpt_gt - kpt_gt[0], vis, kpt_pred - kpt_pred[0])
          
          # pred_pa = batch_compute_similarity_transform_torch(torch.from_numpy(kpt_pred).float().unsqueeze(0), torch.from_numpy(kpt_gt).float().unsqueeze(0))[0].numpy()
          # eval_util_pa.feed(kpt_gt, vis, pred_pa)
          eval_util_pa.feed(kpt_gt, vis, align_w_scale(kpt_gt, kpt_pred))

      mean_ab, _, auc_ab, pck_ab, thresh_ab = eval_util_ab.get_measures(
          _AUC_VAL_MIN, _AUC_VAL_MAX, _AUC_STEPS)
      mean_rr, _, auc_rr, pck_rr, thresh_rr = eval_util_rr.get_measures(
          _AUC_VAL_MIN, _AUC_VAL_MAX, _AUC_STEPS)
      mean_pa, _, auc_pa, pck_pa, thresh_pa = eval_util_pa.get_measures(
          _AUC_VAL_MIN, _AUC_VAL_MAX, _AUC_STEPS)

      tabular_data = [['absolute', mean_ab, auc_ab],
                      ['root-relative', mean_rr, auc_rr],
                      ['procrustes', mean_pa, auc_pa]]
      metrics = ['alignment', 'MPJPE (mm)', 'AUC']
      table = tabulate(tabular_data,
                      headers=metrics,
                      tablefmt='pipe',
                      floatfmt='.4f',
                      numalign='right')
      logger.info('Results: \n' + table)

      # hpe_curve_dir = os.path.join(out_dir,
      #                             "hpe_curve_{}_{}".format(self._name, res_name))
      # os.makedirs(hpe_curve_dir, exist_ok=True)

      # createHTML(hpe_curve_dir, [
      #     curve(thresh_ab, pck_ab, 'Distance in mm',
      #           'Percentage of correct keypoints',
      #           'PCK curve for absolute keypoint error'),
      #     curve(thresh_rr, pck_rr, 'Distance in mm',
      #           'Percentage of correct keypoints',
      #           'PCK curve for root-relative keypoint error'),
      #     curve(thresh_pa, pck_pa, 'Distance in mm',
      #           'Percentage of correct keypoints',
      #           'PCK curve for Procrustes aligned keypoint error'),
      # ])

      results = {
          'absolute': {
              'mpjpe': mean_ab,
              'auc': auc_ab
          },
          'root-relative': {
              'mpjpe': mean_rr,
              'auc': auc_rr
          },
          'procrustes': {
              'mpjpe': mean_pa,
              'auc': auc_pa
          },
      }

      logger.info('Evaluation complete.')

    return results
