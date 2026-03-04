from torch.utils.tensorboard import SummaryWriter
import os, utils, glob, losses, sys, torch
from torch.utils.data import DataLoader
from data import datasets, trans
import numpy as np
from collections import OrderedDict
from torchvision import transforms
from torch import optim
from PIL import Image
import matplotlib.pyplot as plt
from natsort import natsorted
from models.MaxVIT import CONFIGS as CONFIGS_TM
import models.MaxVIT_ablate as MaxVIT_ablate

class Logger(object):
    def __init__(self, save_dir):
        self.terminal = sys.stdout
        self.log = open(save_dir+"logfile.log", "a")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        pass

def main():
    batch_size = 4
    train_dir = '/data/xuqi/datasets/ACDC/Train/'
    val_dir = '/data/xuqi/datasets/ACDC/Test/'
    weights = [1, 1] # loss weights
    save_dir = 'min-MaxVIT_maxVit_conv/'
    experiments_root = 'ACDC/experiments/'+save_dir

    if not os.path.exists(experiments_root +'images/'):
        os.makedirs(experiments_root +'images/')
    if not os.path.exists('ACDC/logs/'+save_dir):
        os.makedirs('ACDC/logs/'+save_dir)
    sys.stdout = Logger('ACDC/logs/'+save_dir)
    lr = 0.0002 # learning rate
    epoch_start = 0
    max_epoch = 500 #max traning epoch
    cont_training = False #if continue training

    '''
    Initialize model
    '''
    config = CONFIGS_TM['MaxVIT']
    model = MaxVIT_ablate.Min_MaxViT_maxVit_Conv(config)
    model.cuda()

    total_num = sum(p.numel() for p in model.parameters())
    print('model parameter number:', total_num/1e6)

    '''
    Initialize spatial transformation function
    '''
    reg_model = utils.register_model(config.img_size, 'nearest')
    reg_model.cuda()
    reg_model_bilin = utils.register_model(config.img_size, 'bilinear')
    reg_model_bilin.cuda()

    '''
    If continue from previous training
    '''
    if cont_training:
        epoch_start = 201
        model_dir = 'ACDC/experiments/'+save_dir
        updated_lr = round(lr * np.power(1 - (epoch_start) / max_epoch,0.9),8)
        best_model = torch.load(model_dir + natsorted(os.listdir(model_dir))[-1])['state_dict']
        print('Model: {} loaded!'.format(natsorted(os.listdir(model_dir))[-1]))
        model.load_state_dict(best_model)
    else:
        updated_lr = lr

    '''
    Initialize training
    '''
    train_composed = transforms.Compose([trans.MinMax_norm(),
                                         trans.NumpyType((np.float32, np.float32))])
    val_composed = transforms.Compose([trans.MinMax_norm(), 
                                       trans.NumpyType((np.float32, np.int16))])
    
    train_set = datasets.ACDCNiiDataset(glob.glob(train_dir + '*'), transforms=train_composed)
    val_set = datasets.ACDCNiiInferDataset(glob.glob(val_dir + '*'), transforms=val_composed)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=4, pin_memory=True, drop_last=True)

    optimizer = optim.Adam(model.parameters(), lr=updated_lr, weight_decay=0, amsgrad=True)
    criterion_ncc = losses.NCC_vxm()  # L1   NCC_vxm
    criterion_reg = losses.Grad3d(penalty='l2')
    best_dsc = 0
    writer = SummaryWriter(log_dir='ACDC/logs/'+save_dir)
    for epoch in range(epoch_start, max_epoch):
        print('Training Starts')
        '''
        Training
        '''
        loss_all = utils.AverageMeter()
        idx = 0
        for data in train_loader:
            idx += 1
            model.train()
            adjust_learning_rate(optimizer, epoch, max_epoch, lr)
            data = [t.cuda() for t in data]
            x = data[0]
            y = data[1]

            output, flow = model(x, y)

            loss_ncc = criterion_ncc(output, y) * weights[0]
            loss_reg = criterion_reg(flow, y) * weights[1]
            loss = loss_ncc + loss_reg
            loss_all.update(loss.item(), y.numel())
            # compute gradient and do SGD step
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            output, flow = model(y, x)

            loss_ncc = criterion_ncc(output, x) * weights[0]
            loss_reg = criterion_reg(flow, x) * weights[1]
            loss = loss_ncc + loss_reg
            loss_all.update(loss.item(), x.numel())
            # compute gradient and do SGD step
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            print('Iter {} of {} loss {:.4f}, Img Sim: {:.6f}, Reg: {:.6f}'.format(idx, len(train_loader),
                                                                                    loss.item(),
                                                                                    loss_ncc.item(),
                                                                                    loss_reg.item()))


        writer.add_scalar('Loss/train', loss_all.avg, epoch)
        print('Epoch {} loss {:.4f}'.format(epoch, loss_all.avg))
        '''
        Validation
        '''
        eval_dsc = utils.AverageMeter()
        eval_det = utils.AverageMeter()
        grid_img = mk_grid_img(8, 1, config.img_size)

        with torch.no_grad():
            for istep, data in enumerate(val_loader):
                model.eval()
                data = [t.cuda() for t in data]
                x = data[0]
                y = data[1]
                x_seg = data[2]
                y_seg = data[3]

                output = model(x, y)
                def_out = reg_model(x_seg.cuda().float(), output[1].cuda())
                dsc = utils.dice_val_VOI(def_out.long(), y_seg.long())
                eval_dsc.update(dsc.item(), x.size(0))

                tar = y.detach().cpu().numpy()[0, 0, :, :, :]
                jac_det = utils.jacobian_determinant_vxm(output[1].detach().squeeze().cpu().numpy())
                NJD_val = np.sum(jac_det <= 0) / np.prod(tar.shape)
                eval_det.update(NJD_val, x.size(0))

                if istep==0 or istep==10:
                    def_grid = reg_model_bilin(grid_img.float(), output[1].float())
                    visuals = get_current_visuals(data[0], data[1], output[0], output[1], def_grid)
                    save_current_results(visuals, istep, experiments_root+'images/')

        epoch_info = 'Epoch %d/%d' % (epoch + 1, max_epoch)
        valid_Dice_info = 'Valid final DSC: %.4f' % (eval_dsc.avg)
        valid_NJD_info = 'Valid NJD: %.4f' % (eval_det.avg)
        print(' - '.join((epoch_info, valid_Dice_info, valid_NJD_info)), flush=True)

        best_dsc = max(eval_dsc.avg, best_dsc)
        save_checkpoint({
            'epoch': epoch + 1,
            'state_dict': model.state_dict(),
            'best_dsc': best_dsc,
            'optimizer': optimizer.state_dict(),
        }, save_dir='ACDC/experiments/'+save_dir, filename='dsc{:.4f}.pth.tar'.format(eval_dsc.avg))
        writer.add_scalar('DSC/validate', eval_dsc.avg, epoch)
        loss_all.reset()
        del def_out, output
    writer.close()

def get_current_visuals(x, y, x_deform, phi, grid):
    out_dict = OrderedDict()
    out_dict['moving'] = tensor2img(x.detach().float().cpu())
    out_dict['fixed'] = tensor2img(y.detach().float().cpu())
    out_dict['deform'] = tensor2img(x_deform.detach().float().cpu())
    out_dict['field'] = tensor2img(phi.detach().float().cpu())
    out_dict['grid'] = tensor2img(grid.detach().float().cpu())
    return out_dict

def save_current_results(visuals, epoch, save_dir):
    for label, image_numpy in visuals.items():
        img_path = os.path.join(save_dir, 'val_%.3d_%s.png' % (epoch, label))
        image_pil = Image.fromarray(np.uint8(image_numpy))
        image_pil.save(img_path)

def tensor2img(image_tensor, label=None, imtype=np.float32):
    image_numpy = image_tensor.squeeze().cpu().float().numpy()
    image_numpy = (image_numpy - image_numpy.min()) / (image_numpy.max() - image_numpy.min())  # to range [0,1]
    n_dim = len(image_numpy.shape)
    if n_dim == 4:
        nc, nd, nh, nw = image_numpy.shape
        image_numpy = np.transpose(image_numpy[:, int(nd / 2)], (1, 2, 0))
        image_numpy -= np.amin(image_numpy)
        image_numpy /= np.amax(image_numpy)
    elif n_dim == 3 and label == None:
        nd, nh, nw = image_numpy.shape
        image_numpy = image_numpy[int(nd / 2)].reshape(nh, nw, 1)
        image_numpy = np.tile(image_numpy, (1, 1, 3))
    elif n_dim == 3 and label == 'flow2d':
        nd, nh, nw = image_numpy.shape
        image_numpy = np.vstack([image_numpy, np.zeros((1, nh, nw))])
        image_numpy = np.transpose(image_numpy, (1, 2, 0))
    elif n_dim == 2:
        nh, nw = image_numpy.shape
        image_numpy = image_numpy.reshape(nh, nw, 1)
        image_numpy = np.tile(image_numpy, (1, 1, 3))

    image_numpy = image_numpy * 255.0
    return image_numpy.astype(imtype)

def comput_fig(img):
    img = img.detach().cpu().numpy()[0, 0, 12:18, :, :]
    fig = plt.figure(figsize=(12,12), dpi=180)
    for i in range(img.shape[0]):
        plt.subplot(4, 4, i + 1)
        plt.axis('off')
        plt.imshow(img[i, :, :], cmap='gray')
    fig.subplots_adjust(wspace=0, hspace=0)
    return fig

def adjust_learning_rate(optimizer, epoch, MAX_EPOCHES, INIT_LR, power=0.9):
    for param_group in optimizer.param_groups:
        param_group['lr'] = round(INIT_LR * np.power( 1 - (epoch) / MAX_EPOCHES ,power),8)

def mk_grid_img(grid_step, line_thickness=1, grid_sz=(160, 192, 224)):
    grid_img = np.zeros(grid_sz)
    for j in range(0, grid_img.shape[1], grid_step):
        grid_img[:, j+line_thickness-1, :] = 1
    for i in range(0, grid_img.shape[2], grid_step):
        grid_img[:, :, i+line_thickness-1] = 1
    grid_img = grid_img[None, None, ...]
    grid_img = torch.from_numpy(grid_img).cuda()
    return grid_img

def save_checkpoint(state, save_dir='models', filename='checkpoint.pth.tar', max_model_num=3):
    torch.save(state, save_dir+filename)
    model_lists = natsorted(glob.glob(save_dir + '*'))
    while len(model_lists) > max_model_num:
        os.remove(model_lists[0])
        model_lists = natsorted(glob.glob(save_dir + '*'))

if __name__ == '__main__':
    '''
    GPU configuration
    '''
    GPU_iden = 3
    GPU_num = torch.cuda.device_count()
    print('Number of GPU: ' + str(GPU_num))
    for GPU_idx in range(GPU_num):
        GPU_name = torch.cuda.get_device_name(GPU_idx)
        print('     GPU #' + str(GPU_idx) + ': ' + GPU_name)
    torch.cuda.set_device(GPU_iden)
    GPU_avai = torch.cuda.is_available()
    print('Currently using: ' + torch.cuda.get_device_name(GPU_iden) + ' # ' + str(GPU_iden))
    print('If the GPU is available? ' + str(GPU_avai))
    torch.manual_seed(0)
    main()