from vocab import *
import numpy as np
import torch
from torch.autograd import Variable
from k_means import KMeans
from k_means import KMeans
from simple_bucketing import Bucketing
from instance import *
from uninstance import *
import math
import re
import os
import json


class Dataset(object):
    def __init__(self, file_name, max_bucket_num=1, word_num_one_batch=5000, sent_num_one_batch=200,
                 inst_num_max=-1, min_len=1, max_len=300):
        print(f"Dataset file_name: {file_name}"
              f" max_bucket_num: {max_bucket_num} word_num_one_batch: {word_num_one_batch} "
              f"sent_num_one_batch: {sent_num_one_batch} inst_num_max: {inst_num_max} "
              f"min_len: {min_len} max_len: {max_len}")
        self._file_name = file_name
        self._file_name_short = file_name.split('/')[-1]
        print(f"Dataset file_name_short: {self._file_name_short}")

        self._shared_batch_state = None
        self._shared_role = None
        self._use_shared_batch = False

        self._instances = []
        self._batch_num = 125

        self._start_indx = 0  #用于并行数据随机对齐

        print("self._file_name_short", self._file_name_short)
        change_judge = False
        self._domain_id = 1

        if change_judge is False:
            print("未查找到注释，默认文件._domain_id", self._domain_id)

        word_num_total = 0
        with open(self._file_name, mode='r', encoding='utf-8') as f:
            content = f.read().strip()
            
            # 优化点1：使用正则表达式切分，兼容 \n\n 或者多个空行混杂的情况
            trees = re.split(r'\n\s*\n', content)
            
            # 过滤掉可能切分出来的空字符串
            trees = [t for t in trees if t.strip()]
            self.file_len = len(trees)
            
            for tree in trees:
                # 优化点2：正确按行切分这棵树，并去除每一行的首尾空格
                lines = [line.strip() for line in tree.split('\n') if line.strip()]
                length = len(lines)
                
                # 下方的核心逻辑保持你的原样
                if length >= min_len and (max_len < 0 or length <= max_len):
                    if "unlabel" in self._file_name_short:
                        self._instances.append(
                            UnInstance(len(self._instances), lines, self._domain_id))
                        
                        # 保持缩进正确
                        if self.size() == 21265:  
                            break
                    else:
                        self._instances.append(
                            Instance(len(self._instances), lines, self._domain_id))
                        word_num_total += length
                        
                        if (inst_num_max > 0) and (self.size() == inst_num_max):
                            break
        assert self.size() > 0
        print('Reading %s done: %d instances' % (self._file_name_short, self.size()), flush=True)

        self.max_len = 0
        self.word_num_accum_so_far = 0

        self._idx_to_read_next_batch = 0
        self._word_num_one_batch = word_num_one_batch
        self._sent_num_one_batch = sent_num_one_batch
        assert self._word_num_one_batch > 0 or self._sent_num_one_batch > 0

        self._bucket_num = -1
        self._use_bucket = (max_bucket_num > 1)
        self._buckets = None  # [(max_len, inst_num_one_batch, bucket)]
        self._bucket_idx_to_read_next_batch = 0

        if self._use_bucket:
            assert (self._word_num_one_batch > 0)
            len_counter = Counter()
            for inst in self.all_inst:
                len_counter[inst.size()] += 1

            # Automatically decide the bucket num according to the data
            self._bucket_num = int(min(max_bucket_num, math.ceil(len(len_counter) / 1.5),
                                       np.ceil(word_num_total / (2 * self._word_num_one_batch))))
            assert self._bucket_num > 0
            # print(self._bucket_num, word_num_total, len(len_counter))

            # k_classes = KMeans(self._bucket_num, len_counter)
            k_classes = Bucketing(self._bucket_num, len_counter)
            max_len_buckets = k_classes.max_len_in_buckets
            len2bucket_idx = k_classes.len2bucket_idx
            self._bucket_num = len(max_len_buckets)
            buckets = [None] * self._bucket_num
            # Can NOT use [[]] * self._bucket_num, shallow copy issue!
            for inst in self.all_inst:
                b_idx = len2bucket_idx[inst.size()]
                if buckets[b_idx] is None:
                    buckets[b_idx] = [inst]
                else:
                    buckets[b_idx].append(inst)
            batch_num_total = 0
            inst_num_one_batch_buckets = []
            for (i, max_len) in enumerate(max_len_buckets):
                inst_num = len(buckets[i])
                batch_num_to_provide = max(1, round(float(inst_num) * max_len / self._word_num_one_batch),
                                           math.ceil(float(inst_num) / self._sent_num_one_batch))
                print("i, inst_num, max_len, batch_num_to_provide, batch_num_total = ", i, inst_num, max_len,
                      batch_num_to_provide, batch_num_total)
                batch_num_total += batch_num_to_provide
                inst_num_one_batch_this_bucket = math.ceil(inst_num / batch_num_to_provide)
                # The goal is to avoid the last batch of one bucket contains too few instances
                inst_num_one_batch_buckets.append(inst_num_one_batch_this_bucket)
                # assert inst_num_one_batch_this_bucket * (batch_num_to_provide-0.5) < inst_num
            print('%s can provide %d batches in total with %d buckets' %
                  (self._file_name_short, batch_num_total, self._bucket_num), flush=True)
            self._batch_num = batch_num_total
            self._buckets = [(ml, nb, b) for ml, nb, b in zip(max_len_buckets, inst_num_one_batch_buckets, buckets)]

    def bind_shared_batch_state(self, shared_state, role):
        self._shared_batch_state = shared_state
        self._shared_role = role
        self._use_shared_batch = True
    @property
    def file_name_short(self):
        return self._file_name_short

    def size(self):
        return len(self._instances)

    @property
    def batch_num(self):
        return self._batch_num

    @property
    def domain_id(self):
        return self._domain_id

    def _shuffle(self):
        print("")
        # if self._use_bucket:
        #     for (max_len, inst_num, bucket) in self._buckets:
        #         np.random.shuffle(bucket)
        #     np.random.shuffle(self._buckets)
        # else:
        #     np.random.shuffle(self._instances)

    @property
    def all_inst(self):
        return self._instances

    @property
    def all_buckets(self):
        return self._buckets

    def get_one_batch_bucket(self, rewind):
        # rewind = False  #测试不打乱
        if self._bucket_idx_to_read_next_batch >= self._bucket_num:
            self._bucket_idx_to_read_next_batch = 0
            assert 0 == self._idx_to_read_next_batch
            if rewind:
                self._shuffle()
            else:
                return

        max_len, inst_num_one_batch, this_bucket = self._buckets[self._bucket_idx_to_read_next_batch]
        inst_num = len(this_bucket)
        assert inst_num > 0
        assert self._idx_to_read_next_batch < inst_num
        inst_num_left = inst_num - self._idx_to_read_next_batch
        inst_num_for_this_batch = min(inst_num_left, inst_num_one_batch)
        idx_next_batch = self._idx_to_read_next_batch + inst_num_for_this_batch
        self.one_batch = this_bucket[self._idx_to_read_next_batch:idx_next_batch]
        assert len(self.one_batch) > 0
        self.max_len = max_len
        for inst in self.one_batch:
            self.word_num_accum_so_far += inst.size()
        if idx_next_batch >= inst_num:
            assert idx_next_batch == inst_num
            self._bucket_idx_to_read_next_batch += 1
            self._idx_to_read_next_batch = 0
        else:
            self._idx_to_read_next_batch = idx_next_batch

    # When all instances are (nearly) consumed, automatically _shuffle
    #   and be ready for the next batch (user transparent).
    # DO NOT USE indices. USE instance directly instead.
    def get_one_batch(self, _domain_id, rewind=True):
        if self._use_shared_batch:
            return self.get_one_batch_shared(_domain_id,rewind)
        start_idex = self._idx_to_read_next_batch
        judge_finish = False
        self.one_batch = []
        self.max_len = 0  # include w0
        self.word_num_accum_so_far = 0
        to_return = False
        if self._use_bucket:
            self.get_one_batch_bucket(rewind)
            to_return = True
        else: 
            inst_num_left = self.size() - self._idx_to_read_next_batch
            # print("inst_num_left ",inst_num_left )
            if inst_num_left <= 0:
                if rewind:
                    self._shuffle()
                else:
                    to_return = True
                self._idx_to_read_next_batch = 0
                start_idex = 0

        while to_return is False:
            sz = self._instances[self._idx_to_read_next_batch].size()  # include w0
            # print(f"当前实例：{self._instances[self._idx_to_read_next_batch]}")
            if (self._word_num_one_batch > 0) and \
                    (self.word_num_accum_so_far + sz > self._word_num_one_batch + 25):
                break  # not include this instance
            self.one_batch.append(self._instances[self._idx_to_read_next_batch])
            self.word_num_accum_so_far += sz
            self.max_len = max(sz, self.max_len)
            self._idx_to_read_next_batch += 1
            if self._idx_to_read_next_batch >= self.size() or \
                    (self._word_num_one_batch <= 0 and len(self.one_batch) == self._sent_num_one_batch):
                break
        end_idex = self._idx_to_read_next_batch
        batch_indices = list(range(start_idex, end_idex))
        return self.one_batch, self.word_num_accum_so_far, self.max_len, judge_finish, batch_indices
    

    def get_one_batch_shared(self, _domain_id, rewind=True):
        judge_finish = False
        self.one_batch = []
        self.max_len = 0
        self.word_num_accum_so_far = 0

        state = self._shared_batch_state
        if state is None:
            raise ValueError("shared batch state is not bound")

        # zh: 负责产生当前公共 batch
        if _domain_id == 1:
            if state["current_batch_indices"] is None:
                while True:
                    if state["bucket_idx"] >= len(state["buckets"]):
                        if rewind:
                            for _, _, bucket in state["buckets"]:
                                np.random.shuffle(bucket)
                            np.random.shuffle(state["buckets"])
                            state["bucket_idx"] = 0
                            state["offset_in_bucket"] = 0
                        else:
                            return [], 0, 0, judge_finish, 0, 0

                    max_len, inst_num_one_batch, this_bucket = state["buckets"][state["bucket_idx"]]
                    inst_num = len(this_bucket)

                    if state["offset_in_bucket"] >= inst_num:
                        state["bucket_idx"] += 1
                        state["offset_in_bucket"] = 0
                        continue

                    start_idx = state["offset_in_bucket"]
                    inst_num_left = inst_num - start_idx
                    inst_num_for_this_batch = min(inst_num_left, inst_num_one_batch)
                    end_idx = start_idx + inst_num_for_this_batch

                    batch_indices = this_bucket[start_idx:end_idx]

                    state["current_batch_indices"] = batch_indices
                    state["current_max_len"] = max_len
                    state["current_start_idx"] = start_idx
                    state["current_end_idx"] = end_idx
                    break

        batch_indices = state["current_batch_indices"]
        max_len = state["current_max_len"]
        start_idx = state["current_start_idx"]
        end_idx = state["current_end_idx"]

        if batch_indices is None or len(batch_indices) == 0:
            return [], 0, 0, judge_finish, 0, 0

        self.one_batch = [self._instances[idx] for idx in batch_indices]
        self.max_len = max_len
        for inst in self.one_batch:
            self.word_num_accum_so_far += inst.size()

        # 只有 tar 读完后，才推进共享游标到下一批
        if _domain_id == 3:
            _, inst_num_one_batch, this_bucket = state["buckets"][state["bucket_idx"]]
            inst_num = len(this_bucket)

            next_offset = state["current_end_idx"]
            if next_offset >= inst_num:
                state["bucket_idx"] += 1
                state["offset_in_bucket"] = 0
            else:
                state["offset_in_bucket"] = next_offset

            state["current_batch_indices"] = None
            state["current_max_len"] = 0
            state["current_start_idx"] = 0
            state["current_end_idx"] = 0
        # print(f"当前batch_indices：{batch_indices}")
        # for i, inst in enumerate(self.one_batch):
        #     print(f"=== Instance {i} ===")
        #     print(inst)
        return self.one_batch, self.word_num_accum_so_far, self.max_len, judge_finish, batch_indices