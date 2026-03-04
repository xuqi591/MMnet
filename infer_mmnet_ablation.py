import glob
import os, utils, time
from torch.utils.data import DataLoader
from data import datasets, trans
import numpy as np
import torch
from torchvision import transforms
from natsort import natsorted
from models.MaxVIT import CONFIGS as CONFIGS_TM
import models.MaxVIT_ablate as MaxVIT_ablate
import torch.nn as nn

def main():
    test_dir = '/data/xuqi/datasets/ACDC/Test/'
    model_idx = -2

    model_folder = 'min-MaxVIT_maxVit_conv/'
    model_dir = 'ACDC/experiments/' + model_folder
    if 'Val' in test_dir:
        csv_name = model_folder[:-1] + '_Val'
    else:
        csv_name = model_folder[:-1] + '_ACDC'
    dict = ['0','1','2','3']
    if not os.path.exists('Quantitative_Results/'):
        os.makedirs('Quantitative_Results/')
    if os.path.exists('Quantitative_Results/'+csv_name+'.csv'):
        os.remove('Quantitative_Results/'+csv_name+'.csv')

    line = ''
    for i in range(4):
        line = line + ',' + dict[i]
    csv_writter(line +','+'non_jec', 'Quantitative_Results/' + csv_name)

    '''
    Initialize model
    '''
    config = CONFIGS_TM['MaxVIT']
    model = MaxVIT_ablate.Min_MaxViT_maxVit_Conv(config)

    total_num = sum(p.numel() for p in model.parameters())
    print('model parameter number:', total_num/1e6)

    best_model = torch.load(model_dir + natsorted(os.listdir(model_dir))[model_idx], map_location=lambda storage, loc: storage.cuda(torch.cuda.current_device()))['state_dict']
    print('Best model: {}'.format(natsorted(os.listdir(model_dir))[model_idx]))
    model.load_state_dict(best_model)
    model.cuda()

    reg_model = utils.register_model(config.img_size, 'bilinear').cuda()
    test_composed = transforms.Compose([trans.MinMax_norm(), 
                                        trans.NumpyType((np.float32, np.int16)),])
    
    test_set = datasets.ACDCNiiInferDataset(glob.glob(test_dir + '*'), transforms=test_composed)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=1, pin_memory=True, drop_last=True)
    eval_dsc_def = utils.AverageMeter()
    eval_dsc_raw = utils.AverageMeter()
    eval_hsd_def = utils.AverageMeter()
    eval_hsd_raw = utils.AverageMeter()
    eval_det = utils.AverageMeter()
    eval_time = utils.AverageMeter()
    with torch.no_grad():
        stdy_idx = 0
        for data in test_loader:
            model.eval()
            data = [t.cuda() for t in data]
            x = data[0]
            y = data[1]
            x_seg = data[2]
            y_seg = data[3]
            
            iter_start_time = time.time()
            x_def, flow = model(x, y)
            t = (time.time() - iter_start_time)

            x_seg_oh = nn.functional.one_hot(x_seg.long(), num_classes=4)
            x_seg_oh = torch.squeeze(x_seg_oh, 1)
            x_seg_oh = x_seg_oh.permute(0, 4, 1, 2, 3).contiguous()
            #x_segs = model.spatial_trans(x_seg.float(), flow.float())
            x_segs = []
            for i in range(x_seg_oh.shape[1]):
                def_seg = reg_model(x_seg_oh[:, i:i + 1, ...].float(), flow.float())
                x_segs.append(def_seg)
            x_segs = torch.cat(x_segs, dim=1)
            def_out = torch.argmax(x_segs, dim=1, keepdim=True)
            del x_segs, x_seg_oh
            #def_out = reg_model([x_seg.cuda().float(), flow.cuda()])
            tar = y.detach().cpu().numpy()[0, 0, :, :, :]
            jac_det = utils.jacobian_determinant_vxm(flow.detach().cpu().numpy()[0, :, :, :, :])
            line = utils.dice_val_substruct(def_out.long(), y_seg.long(), stdy_idx)
            line = line +','+str(np.sum(jac_det <= 0)/np.prod(tar.shape))
            csv_writter(line, 'Quantitative_Results/' + csv_name)
            eval_det.update(np.sum(jac_det <= 0) / np.prod(tar.shape), x.size(0))
            

            dsc_trans = utils.dice_val_VOI(def_out.long(), y_seg.long())
            hsd_trans = utils.hausdorff_VOI(def_out.long(), y_seg.long())
            
            print('Idx-{} Trans dsc: {:.4f}, Raw dsc: {:.4f} Trans hsd: {:.4f} | time: {:.3f}'.format(stdy_idx, 
                                                                                                        dsc_trans.item(),
                                                                                                        0,
                                                                                                        hsd_trans.item(),
                                                                                                        t))
            eval_dsc_def.update(dsc_trans.item(), x.size(0))
            eval_dsc_raw.update(0, x.size(0))
            eval_hsd_def.update(hsd_trans.item(), x.size(0))
            eval_hsd_raw.update(0, x.size(0))
            eval_time.update(t, 1)
            stdy_idx += 1

        line = 'Deformed DSC: {:.4f} +- {:.4f}, Affine DSC: {:.4f} +- {:.4f}'.format(eval_dsc_def.avg,
                                                                                    eval_dsc_def.std,
                                                                                    eval_dsc_raw.avg,
                                                                                    eval_dsc_raw.std)
        print(line)
        line1 = 'Deformed HSD: {:.4f} +- {:.4f}, Affine HSD: {:.4f} +- {:.4f}'.format(eval_hsd_def.avg,
                                                                                      eval_hsd_def.std,
                                                                                      eval_hsd_raw.avg,
                                                                                      eval_hsd_raw.std)
        print(line1)
        line2 = ' deformed det: {:.6f}, std: {:.6f}, time: {:.3f}'.format(eval_det.avg, eval_det.std, eval_time.avg)
        print(line2)
        csv_writter(line, 'Quantitative_Results/' + csv_name)
        csv_writter(line1, 'Quantitative_Results/' + csv_name)
        csv_writter(line2, 'Quantitative_Results/' + csv_name)

def csv_writter(line, name):
    with open(name+'.csv', 'a') as file:
        file.write(line)
        file.write('\n')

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
