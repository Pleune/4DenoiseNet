#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.

import torch
import torch.nn as nn
import torch.optim as optim
import torch.backends.cudnn as cudnn
import importlib.util
import yaml
import time
from PIL import Image
import __init__ as booger
import collections
import copy
import cv2
import os
import numpy as np

from common.dataset_paths import scene_dir_name
from tasks.semantic.modules.FourDenoiseNet import *
#from tasks.semantic.modules.WeatherNet import *

class User():
  def __init__(self, ARCH, DATA, datadir, logdir, modeldir,split,mc=30):
    # parameters
    self.ARCH = ARCH
    self.DATA = DATA
    self.datadir = datadir
    self.logdir = logdir
    self.modeldir = modeldir
    self.split = split
    self.mc = mc

    # get the data
    parser_path = booger.TRAIN_PATH + '/tasks/semantic/dataset/' + self.DATA["name"] + '/parser.py'
    spec = importlib.util.spec_from_file_location("parserModule", parser_path)
    parserModule = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parserModule)
    self.parser = parserModule.Parser(root=self.datadir,
                                      train_sequences=self.DATA["split"]["train"],
                                      valid_sequences=self.DATA["split"]["valid"],
                                      test_sequences=self.DATA["split"]["test"],
                                      split = self.split,
                                      labels=self.DATA["labels"],
                                      color_map=self.DATA["color_map"],
                                      learning_map=self.DATA["learning_map"],
                                      learning_map_inv=self.DATA["learning_map_inv"],
                                      sensor=self.ARCH["dataset"]["sensor"],
                                      max_points=self.ARCH["dataset"]["max_points"],
                                      batch_size=1,
                                      workers=self.ARCH["train"]["workers"],
                                      gt=True,
                                      shuffle_train=False,
                                      files=self.DATA.get("files"),
                                      version=self.DATA.get("version", "v1.0-trainval"))

    # concatenate the encoder and the head
    with torch.no_grad():
        torch.nn.Module.dump_patches = True
        self.model = NN(self.parser.get_n_classes(), ARCH)
        #self.model = nn.DataParallel(self.model)
        w_dict = torch.load(modeldir + "/FourDenoiseNet_valid_best",
                            map_location=lambda storage, loc: storage,
                            weights_only=False)
        self.model.load_state_dict(w_dict['state_dict'], strict=True)

    
    # GPU?
    self.gpu = False
    self.model_single = self.model
    if hasattr(torch, "xpu") and torch.xpu.is_available():
      self.device = torch.device("xpu")
    elif torch.cuda.is_available():
      self.device = torch.device("cuda")
    else:
      self.device = torch.device("cpu")
    print("Infering in device: ", self.device)
    if self.device.type in ("cuda", "xpu"):
      self.gpu = True
      self.model = self.model.to(self.device)

  def infer(self):
    cnn = []
    
    if self.split == None:

        self.infer_subset(loader=self.parser.get_train_set(),
                          to_orig_fn=self.parser.to_original, cnn=cnn)

        # do valid set
        self.infer_subset(loader=self.parser.get_valid_set(),
                          to_orig_fn=self.parser.to_original, cnn=cnn)
        # do test set
        self.infer_subset(loader=self.parser.get_test_set(),
                          to_orig_fn=self.parser.to_original, cnn=cnn)


    elif self.split == 'valid':
        self.infer_subset(loader=self.parser.get_valid_set(),
                        to_orig_fn=self.parser.to_original, cnn=cnn)
    elif self.split == 'train':
        self.infer_subset(loader=self.parser.get_train_set(),
                        to_orig_fn=self.parser.to_original, cnn=cnn)
    else:
        self.infer_subset(loader=self.parser.get_test_set(),
                        to_orig_fn=self.parser.to_original, cnn=cnn)
    print("Mean CNN inference time:{}\t std:{}".format(np.mean(cnn), np.std(cnn)))
    print("Total Frames:{}".format(len(cnn)))
    print("Finished Infering")

    return

  def infer_subset(self, loader, to_orig_fn, cnn):
    # switch to evaluate mode

    self.model.eval()
    
    # empty the cache to infer in high res
    if self.gpu:
      torch.cuda.empty_cache()

    with torch.no_grad():
      end = time.time()

      for i, batch in enumerate(loader):
        # Fields by position, not by a fixed 16-name unpack: the nuScenes
        # parser adds a 17th field (the aggregated radar vector) in
        # `radar_mode: end`, and that element must reach the model.
        proj_in, pre_proj_in, proj_mask, _, _, path_seq, path_name = batch[:7]
        radar_vec = batch[16] if len(batch) > 16 else None
        p_x, p_y, proj_range, unproj_range, unproj_xyz, npoints = (
            batch[7], batch[8], batch[9], batch[10], batch[12], batch[15])
        # first cut to rela size (batch size one allows it)
        p_x = p_x[0, :npoints]
        p_y = p_y[0, :npoints]
        unproj_xyz = unproj_xyz[0, :npoints, :]
        proj_range = proj_range[0, :npoints]
        unproj_range = unproj_range[0, :npoints]
        path_seq = path_seq[0]
        path_name = path_name[0]

        if self.gpu:
          proj_in = proj_in.to(self.device)
          pre_proj_in = pre_proj_in.to(self.device)
          proj_mask = proj_mask.to(self.device)
          p_x = p_x.to(self.device)
          p_y = p_y.to(self.device)
          if radar_vec is not None:
            radar_vec = radar_vec.to(self.device)
          
        #compute output
        end = time.time()
        # `proj_mask` tells the KNN block which pixels hold a real return, so
        # invalid (padded) pixels stop steering neighbour selection.
        proj_output = self.model(proj_in, pre_proj_in, radar_vec,
                                 proj_mask=proj_mask)
        proj_argmax = proj_output[0].argmax(dim=0)
        if self.gpu:
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            elif self.device.type == "xpu":
                torch.xpu.synchronize()
        res = time.time() - end
        print("Network seq", path_seq, "scan", path_name,
              "in", res, "sec")
        end = time.time()
        cnn.append(res)
            
        # put in original pointcloud using indexes
        unproj_argmax = proj_argmax[p_y, p_x]

        # hack to prevent unvalid points to be classified wrongly
        unproj_argmax[torch.all(unproj_xyz == -1.0, axis=1)] = 1

        # save scan
        # get the first scan in batch and project scan
        pred_np = unproj_argmax.cpu().numpy()
        pred_np = pred_np.reshape((-1)).astype(np.int32)

        # map to original label
        pred_np = to_orig_fn(pred_np)

        # save scan
        path = os.path.join(self.logdir, "sequences",
                            scene_dir_name(path_seq), "predictions", path_name)
        pred_np.tofile(path)

