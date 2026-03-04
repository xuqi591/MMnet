import glob
import os, utils
from data import trans
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
import matplotlib.pyplot as plt
from natsort import natsorted
from models.MaxVIT import CONFIGS as CONFIGS_TM
import models.MaxVIT as MaxVIT
import SimpleITK as sitk

def main():
    test_dir = '/data/xuqi/datasets/ACDC/Test/'
    files = sorted(glob.glob(test_dir + '*'))
    model_idx = -2
    img_size = (32, 128, 128)

    model_folder = 'MaxVIT_interv2_c64_b4_lr0.0002_ncc/'
    model_dir = 'ACDC/experiments/' + model_folder
    save_dir = 'ACDC_Results/000/' + model_folder

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    config = CONFIGS_TM['MaxVIT']
    model = MaxVIT.MaxViT_InteractionV2(config)

    best_model = torch.load(model_dir + natsorted(os.listdir(model_dir))[model_idx], map_location=lambda storage, loc: storage.cuda(0))['state_dict']
    print('Best model: {}'.format(natsorted(os.listdir(model_dir))[model_idx]))
    model.load_state_dict(best_model)
    model.cuda()
    reg_model = utils.register_model(img_size, 'bilinear')
    reg_model.cuda()
    test_composed = transforms.Compose([trans.MinMax_norm(),
                                        trans.NumpyType((np.float32, np.int16)),
                                        ])

    with torch.no_grad():
        stdy_idx = 0
        data = read_data(files[stdy_idx], test_composed)
        model.eval()
        data = [t.cuda() for t in data]
        x = data[0]
        y = data[1]
        x_seg = data[2]
        y_seg = data[3]

        output = model(x, y)
        flow = output[1]
        x_def = output[0]
        print(flow.detach().cpu().numpy().max(), flow.detach().cpu().numpy().min())
        x_seg_oh = nn.functional.one_hot(x_seg.long(), num_classes=4)
        x_seg_oh = torch.squeeze(x_seg_oh, 1)
        x_seg_oh = x_seg_oh.permute(0, 4, 1, 2, 3).contiguous()
        #x_segs = model.spatial_trans(x_seg.float(), flow.float())
        x_segs = []
        for i in range(4):
            def_seg = reg_model(x_seg_oh[:, i:i + 1, ...].float(), flow.float())
            x_segs.append(def_seg)
        x_segs = torch.cat(x_segs, dim=1)
        def_out = torch.argmax(x_segs, dim=1, keepdim=True)
        del x_segs, x_seg_oh
        
        def_out = def_out.detach().cpu().numpy()[0, 0]
        print(def_out.max(), def_out.min(), def_out.dtype)
        save_nii(x.detach().cpu().numpy()[0, 0], save_dir +  "img_m_%.3d.nii.gz" % stdy_idx)
        save_nii(x_seg.detach().cpu().numpy()[0, 0].astype(np.int16), save_dir +  "seg_m_%.3d.nii.gz" % stdy_idx)
        save_nii(y.detach().cpu().numpy()[0, 0], save_dir +  "img_f_%.3d.nii.gz" % stdy_idx)
        save_nii(y_seg.detach().cpu().numpy()[0, 0].astype(np.int16), save_dir +  "seg_f_%.3d.nii.gz" % stdy_idx)
        save_nii(x_def.detach().cpu().numpy()[0, 0], save_dir +  "defimg_%.3d.nii.gz" % stdy_idx)
        save_nii(def_out.astype(np.int16), save_dir +  "defseg_%.3d.nii.gz" % stdy_idx)
        save_flow(flow.permute(1, 0, 2, 3, 4).detach().cpu().numpy(), save_dir +  "flow_%.3d.nii.gz" % stdy_idx)
            
            # print('Idx-{} Trans dsc: {:.4f}, Raw dsc: {:.4f}'.format(stdy_idx, dsc_trans.item(),dsc_raw.item()))


def csv_writter(line, name):
    with open(name+'.csv', 'a') as file:
        file.write(line)
        file.write('\n')

def read_data(f_path, transforms):
        files = glob.glob(f_path + "/*_gt.nii.gz")
        x, x_seg = read_nii(files[0])
        y, y_seg = read_nii(files[1])
        x, y = x[None, ...], y[None, ...]
        x_seg, y_seg= x_seg[None, ...], y_seg[None, ...]
        x, x_seg = transforms([x, x_seg])
        y, y_seg = transforms([y, y_seg])
        x = np.ascontiguousarray(x[None, ...])# [Bsize,channelsHeight,,Width,Depth]
        y = np.ascontiguousarray(y[None, ...])
        x_seg = np.ascontiguousarray(x_seg[None, ...])  # [Bsize,channelsHeight,,Width,Depth]
        y_seg = np.ascontiguousarray(y_seg[None, ...])
        x, y, x_seg, y_seg = torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(x_seg), torch.from_numpy(y_seg)
        return x, y, x_seg, y_seg

def read_nii(fname):
    image_fname = fname.split('_gt.nii.gz')[0] + '.nii.gz'
    seg_fname = fname

    sitk_image=sitk.ReadImage(image_fname)
    img = sitk.GetArrayFromImage(sitk_image)
    multi_label_image=sitk.ReadImage(seg_fname)
    seg = sitk.GetArrayFromImage(multi_label_image)

    return img, seg

def save_nii(pixel_array, save_name, spacing=None, origin=None, direction=None):
    if spacing is None:
        spacing = (1.5,1.5,2.5)
    if origin is None:
        origin = (0,0,0)
    if direction is None:
        direction = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    savedImg = sitk.GetImageFromArray(pixel_array)
    savedImg.SetOrigin(origin)
    savedImg.SetDirection(direction)
    savedImg.SetSpacing(spacing)
    sitk.WriteImage(savedImg, save_name)

def save_flow(pixel_array, save_name, spacing=None, origin=None, direction=None):
    if spacing is None:
        spacing = (1.0,1.0,1.0,1.0,1.0)
    if origin is None:
        origin = (0,0,0,0,0)
    if direction is None:
        direction = (1.0, 0.0, 0.0, 0.0, 0.0, 
                     0.0, 1.0, 0.0, 0.0, 0.0, 
                     0.0, 0.0, 1.0, 0.0, 0.0, 
                     0.0, 0.0, 0.0, 1.0, 0.0, 
                     0.0, 0.0, 0.0, 0.0, 1.0)
    savedImg = sitk.GetImageFromArray(pixel_array)
    savedImg.SetOrigin(origin)
    savedImg.SetDirection(direction)
    savedImg.SetSpacing(spacing)
    sitk.WriteImage(savedImg, save_name)

if __name__ == '__main__':
    '''
    GPU configuration
    '''
    GPU_iden = 7
    GPU_num = torch.cuda.device_count()
    print('Number of GPU: ' + str(GPU_num))
    for GPU_idx in range(GPU_num):
        GPU_name = torch.cuda.get_device_name(GPU_idx)
        print('     GPU #' + str(GPU_idx) + ': ' + GPU_name)
    torch.cuda.set_device(GPU_iden)
    GPU_avai = torch.cuda.is_available()
    print('Currently using: ' + torch.cuda.get_device_name(GPU_iden) + ' # ' + str(GPU_iden))
    print('If the GPU is available? ' + str(GPU_avai))
    main()
