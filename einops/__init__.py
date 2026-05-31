import torch
import re


def rearrange(tensor, pattern, **axes_lengths):
    left, right = pattern.split('->')
    left = left.strip()
    right = right.strip()
    
    if pattern == "b (c k) n -> b c k n":
        c = axes_lengths['c']
        k = axes_lengths['k']
        b, ck, n = tensor.shape
        return tensor.view(b, c, k, n)
    
    if pattern == "b k h w -> b 1 k (h w)":
        b, k, h, w = tensor.shape
        return tensor.view(b, k, h * w).unsqueeze(1)
    
    if pattern == "b c (h w) -> b c h w":
        h = axes_lengths['h']
        w = axes_lengths['w']
        b, c, hw = tensor.shape
        return tensor.view(b, c, h, w)
    
    if pattern == "b t c h w -> b c t h w":
        return tensor.permute(0, 2, 1, 3, 4)
    
    if pattern == "b t c h w -> (b t) c h w":
        b, t, c, h, w = tensor.shape
        return tensor.contiguous().view(b * t, c, h, w)
    
    if pattern == "b (c k) n -> b c k n":
        c = axes_lengths['c']
        k = axes_lengths['k']
        b, ck, n = tensor.shape
        return tensor.view(b, c, k, n)
    
    if pattern == "b k h w -> b 1 k (h w)":
        b, k, h, w = tensor.shape
        return tensor.view(b, k, h * w).unsqueeze(1)
    
    if pattern == "b (t c) h w -> b t c h w":
        t = axes_lengths.get('t', 4)
        c = axes_lengths.get('c', 32)
        b, tc, h, w = tensor.shape
        return tensor.view(b, t, c, h, w)
    
    if pattern == "(b t) c h w -> b t c h w":
        t = axes_lengths['t']
        bt, c, h, w = tensor.shape
        b = bt // t
        return tensor.view(b, t, c, h, w)
    
    if pattern == "b c h w -> b (h w) c":
        b, c, h, w = tensor.shape
        return tensor.permute(0, 2, 3, 1).contiguous().view(b, h * w, c)
    
    if pattern == "b (h w) c -> b c h w":
        h = axes_lengths['h']
        w = axes_lengths['w']
        b, hw, c = tensor.shape
        return tensor.view(b, h, w, c).permute(0, 3, 1, 2)
    
    if pattern == "b t c h w -> b (t c) h w":
        b, t, c, h, w = tensor.shape
        return tensor.contiguous().view(b, t * c, h, w)
    
    if pattern == "b c t h w -> b t c h w":
        return tensor.permute(0, 2, 1, 3, 4)
    
    return _generic_rearrange(tensor, pattern, **axes_lengths)


def _generic_rearrange(tensor, pattern, **axes_lengths):
    left, right = pattern.split('->')
    left = left.strip()
    right = right.strip()
    
    def tokenize(s):
        tokens = []
        i = 0
        while i < len(s):
            if s[i] == '(':
                j = s.find(')', i)
                tokens.append(s[i:j+1])
                i = j + 1
            elif s[i].isspace():
                i += 1
            else:
                j = i
                while j < len(s) and not s[j].isspace() and s[j] != ')':
                    j += 1
                tokens.append(s[i:j])
                i = j
        return tokens
    
    left_tokens = tokenize(left)
    right_tokens = tokenize(right)
    
    def count_dims(tokens):
        count = 0
        for t in tokens:
            if t.startswith('('):
                count += 1
            else:
                count += 1
        return count
    
    left_num_dims = count_dims(left_tokens)
    if left_num_dims != tensor.dim():
        raise ValueError(f"Expected {left_num_dims} dims, got {tensor.dim()}")
    
    shape_dict = {}
    idx = 0
    for t in left_tokens:
        if t.startswith('('):
            inner = t[1:-1].strip().split()
            total = tensor.shape[idx]
            remaining = total
            for i, name in enumerate(inner):
                if name in axes_lengths:
                    shape_dict[name] = axes_lengths[name]
                    remaining = remaining // axes_lengths[name]
                elif i == len(inner) - 1:
                    shape_dict[name] = remaining
            idx += 1
        else:
            shape_dict[t] = tensor.shape[idx]
            idx += 1
    
    current = tensor
    
    new_shape = []
    for t in left_tokens:
        if t.startswith('('):
            inner = t[1:-1].strip().split()
            for name in inner:
                new_shape.append(shape_dict[name])
        else:
            new_shape.append(shape_dict[t])
    
    current = current.view(*new_shape)
    
    left_names = []
    for t in left_tokens:
        if t.startswith('('):
            left_names.extend(t[1:-1].strip().split())
        else:
            left_names.append(t)
    
    right_names = []
    for t in right_tokens:
        if t.startswith('('):
            right_names.extend(t[1:-1].strip().split())
        else:
            right_names.append(t)
    
    right_expanded = []
    for t in right_tokens:
        if t.startswith('('):
            right_expanded.extend(t[1:-1].strip().split())
        elif t == '1':
            right_expanded.append(None)
        else:
            right_expanded.append(t)
    
    current_idx = 0
    result = current
    permute_order = []
    for name in right_expanded:
        if name is None:
            result = result.unsqueeze(len(permute_order))
            permute_order.append(len(permute_order) - 1)
        elif name in left_names:
            permute_order.append(left_names.index(name))
        elif name in axes_lengths:
            result = result.unsqueeze(len(permute_order))
            expand_shape = list(result.shape)
            expand_shape[len(permute_order)] = axes_lengths[name]
            result = result.expand(*expand_shape)
            permute_order.append(len(permute_order) - 1)
            shape_dict[name] = axes_lengths[name]
    
    if permute_order != list(range(len(permute_order))):
        valid_permute = []
        seen = set()
        for p in permute_order:
            if p not in seen:
                valid_permute.append(p)
                seen.add(p)
        result = result.permute(*valid_permute)
    
    final_shape = []
    for t in right_tokens:
        if t.startswith('('):
            inner = t[1:-1].strip().split()
            merged = 1
            for name in inner:
                if name in shape_dict:
                    merged *= shape_dict[name]
                elif name in axes_lengths:
                    merged *= axes_lengths[name]
            final_shape.append(merged)
        elif t == '1':
            final_shape.append(1)
        elif t in shape_dict:
            final_shape.append(shape_dict[t])
        elif t in axes_lengths:
            final_shape.append(axes_lengths[t])
    
    result = result.contiguous().view(*final_shape)
    
    return result


def repeat(tensor, pattern, **axes_lengths):
    left, right = pattern.split('->')
    left = left.strip()
    right = right.strip()
    
    left_names = left.split()
    
    if pattern == "b c -> (b t) c h w":
        t = axes_lengths['t']
        h = axes_lengths['h']
        w = axes_lengths['w']
        b, c = tensor.shape
        result = tensor.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
        result = result.expand(b, t, c, h, w)
        return result.contiguous().view(b * t, c, h, w)
    
    if pattern == "b -> (b t)":
        t = axes_lengths['t']
        b = tensor.shape[0]
        return tensor.unsqueeze(1).expand(b, t).contiguous().view(b * t)
    
    if pattern == "b c -> b c t":
        t = axes_lengths['t']
        b, c = tensor.shape
        return tensor.unsqueeze(-1).expand(b, c, t)
    
    if pattern == "b -> b t":
        t = axes_lengths['t']
        b = tensor.shape[0]
        return tensor.unsqueeze(-1).expand(b, t)
    
    return _generic_repeat(tensor, pattern, **axes_lengths)


def _generic_repeat(tensor, pattern, **axes_lengths):
    left, right = pattern.split('->')
    left = left.strip()
    right = right.strip()
    
    left_names = left.split()
    
    if len(left_names) != tensor.dim():
        raise ValueError(f"Expected {len(left_names)} dims, got {tensor.dim()}")
    
    def tokenize(s):
        tokens = []
        i = 0
        while i < len(s):
            if s[i] == '(':
                j = s.find(')', i)
                tokens.append(s[i:j+1])
                i = j + 1
            elif s[i].isspace():
                i += 1
            else:
                j = i
                while j < len(s) and not s[j].isspace() and s[j] != ')':
                    j += 1
                tokens.append(s[i:j])
                i = j
        return tokens
    
    right_tokens = tokenize(right)
    
    shape_dict = dict(zip(left_names, tensor.shape))
    shape_dict.update(axes_lengths)
    
    right_names = []
    for t in right_tokens:
        if t.startswith('('):
            right_names.extend(t[1:-1].strip().split())
        else:
            right_names.append(t)
    
    current = tensor
    for name in right_names:
        if name not in left_names:
            idx = right_names.index(name)
            current = current.unsqueeze(idx)
    
    expand_shape = []
    for name in right_names:
        if name in left_names:
            expand_shape.append(shape_dict[name])
        else:
            expand_shape.append(axes_lengths.get(name, 1))
    
    current = current.expand(*expand_shape)
    
    final_shape = []
    for t in right_tokens:
        if t.startswith('('):
            inner = t[1:-1].strip().split()
            merged = 1
            for name in inner:
                merged *= shape_dict.get(name, axes_lengths.get(name, 1))
            final_shape.append(merged)
        else:
            final_shape.append(shape_dict.get(t, axes_lengths.get(t, 1)))
    
    current = current.contiguous().view(*final_shape)
    
    return current
