import os


subject_name = 'male-4-casual'
# 定义路径
facedata_path = os.path.join('/home/yuanhai/myprogram/SplattingAvatarEdit/data/peoplesnapshot/', subject_name,'facedata')

alpha_path = os.path.join(facedata_path, 'alpha')
checkpoint_path = os.path.join(facedata_path, 'checkpoint')
imgs_path = os.path.join(facedata_path, 'imgs')
parsing_path = os.path.join(facedata_path, 'parsing')

# 错误文件ID列表
error_list = [246,247,532,533,534,535,536,780,781]
# error_list += [i for i in range(533,540)]

# 删除函数
def delete_error_files(path, error_list):
    for file_name in os.listdir(path):
        # 检查文件名是否包含错误ID
        if any(str(error) in file_name for error in error_list):
            file_path = os.path.join(path, file_name)
            if os.path.isfile(file_path):
                print(f"Deleting file: {file_path}")
                os.remove(file_path)

# 删除包含error的文件
for path in [alpha_path, checkpoint_path, imgs_path, parsing_path]:
    delete_error_files(path, error_list)
