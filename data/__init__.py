"""create dataset and dataloader"""
import logging
from re import split
import torch.utils.data
from torch.utils.data.distributed import DistributedSampler 
import torch.distributed as dist

def create_dataloader(dataset, dataset_opt, phase):
    """create dataloader """
    if phase == 'train':
        if dist.is_available() and dist.is_initialized():
            sampler = DistributedSampler(dataset, shuffle=dataset_opt['use_shuffle'])
            shuffle = False
        else:
            sampler = None
            shuffle = dataset_opt['use_shuffle']

        return torch.utils.data.DataLoader(
            dataset,
            batch_size=dataset_opt['batch_size'],
            shuffle=shuffle,
            num_workers=dataset_opt['num_workers'],
            sampler=sampler,
            pin_memory=True)
            
    elif phase == 'val':
        return torch.utils.data.DataLoader(
            dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=True)
    else:
        raise NotImplementedError(
            'Dataloader [{:s}] is not found.'.format(phase))


def create_dataset(dataset_opt, phase):
    """create dataset"""
    mode = dataset_opt['mode']
    from data.LRHR import LRHRDataset as D
    # dataset = D(dataroot=dataset_opt['dataroot'],
    #             datatype=dataset_opt['datatype'],
    #             l_resolution=dataset_opt['l_resolution'],
    #             r_resolution=dataset_opt['r_resolution'],
    #             split=phase,
    #             data_len=dataset_opt['data_len'],
    #             need_LR=(mode == 'LRHR')
    #             )
    dataset = D(dataset_opt, phase)
    logger = logging.getLogger('base')
    if dist.get_rank() == 0:
        logger.info('Dataset [{:s} - {:s}] is created.'.format(dataset.__class__.__name__,
                                                           dataset_opt['name']))
    return dataset
