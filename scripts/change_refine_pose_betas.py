import numpy as np
import os

change_dir  = '/home/yuanhai/myprogram/EdgeAvatar/data/zju_mocap_crop/387_crop/poses'


pose_file = dict(np.load('/home/yuanhai/myprogram/EdgeAvatar/data/zju_mocap_crop/387_crop/poses.npz'))
beta = pose_file['betas']

test = dict(np.load(os.path.join(change_dir,'anim_nerf_test.npz')))
train= dict(np.load(os.path.join(change_dir,'anim_nerf_test.npz')))

test['betas'] *= 0.0
train['betas'] *= 0.0

test['betas'] += beta
train['betas'] += beta

#保存回原路径原名称
np.savez(os.path.join(change_dir,'anim_nerf_test.npz'), **test)
np.savez(os.path.join(change_dir,'anim_nerf_train.npz'), **train)


print(111)