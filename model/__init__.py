import logging
logger = logging.getLogger('base')
import torch.distributed as dist

def create_model(opt):
    from .model import DDPM as M
    m = M(opt)
    if dist.get_rank() == 0:
        logger.info('Model [{:s}] is created.'.format(m.__class__.__name__))
    return m
