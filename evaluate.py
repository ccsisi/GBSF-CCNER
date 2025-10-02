def eval_sentence(y_pred, words, evltag=['E', 'S']):
    seg_pred = []
    word_pred = ''
    for i in range(len(y_pred)):
        word_pred += words[i]
        if y_pred[i] in evltag:
            seg_pred.append(word_pred)
            word_pred = ''
    seg_pred_str = ' '.join(seg_pred)
    return seg_pred_str


def cws_evaluate_word_PRF(y_pred, y, evltag=['E', 'S']):
    cor_num = 0
    yp_wordnum = sum([y_pred.count(c) for c in evltag])
    yt_wordnum = sum([y.count(c) for c in evltag])
    start = 0
    for i in range(len(y)):
        if y[i] in evltag:
            flag = True
            for j in range(start, i+1):
                if y[j] != y_pred[j]:
                    flag = False
            if flag:
                cor_num += 1
            start = i+1

    P = cor_num / float(yp_wordnum) if yp_wordnum > 0 else -1
    R = cor_num / float(yt_wordnum) if yt_wordnum > 0 else -1
    F = 2 * P * R / (P + R)
    return P, R, F


def cws_evaluate_OOV(y_pred_list, y_list, sentence_list, word2id, evltag=['E', 'S']):
    cor_num = 0
    yt_wordnum = 0
    for y_pred, y, sentence in zip(y_pred_list, y_list, sentence_list):
        start = 0
        for i in range(len(y)):
            if y[i] in evltag:
                word = ''.join(sentence[start:i+1])
                if word in word2id:
                    start = i + 1
                    continue
                flag = True
                yt_wordnum += 1
                for j in range(start, i+1):
                    if y[j] != y_pred[j]:
                        flag = False
                if flag:
                    cor_num += 1
                start = i + 1

    OOV = cor_num / float(yt_wordnum) if yt_wordnum > 0 else -1
    return OOV


def get_NER_scores(golden_lists, predict_lists):
    sent_num = len(golden_lists)
    golden_full = []
    predict_full = []
    right_full = []
    right_tag = 0

    # Initialize per-type statistics
    entity_types = set()
    type_stats = {}
    
    # First pass: collect all entity types
    for idx in range(sent_num):
        golden_list = golden_lists[idx]
        for label in golden_list:
            if label.startswith('B-') or label.startswith('S-'):
                entity_type = label[2:]
                if not entity_type:  # Skip empty entity types
                    print(f"Warning: Empty entity type found in sentence {idx}, label: {label}")
                    continue
                entity_types.add(entity_type)
                if entity_type not in type_stats:
                    type_stats[entity_type] = {
                        'golden_num': 0,
                        'predict_num': 0,
                        'right_num': 0
                    }

    # Second pass: calculate statistics
    for idx in range(sent_num):
        golden_list = golden_lists[idx]
        predict_list = predict_lists[idx]
        
        # Calculate token-level accuracy
        for idy in range(len(golden_list)):
            if golden_list[idy] == predict_list[idy]:
                right_tag += 1
        
        # Get entity matrices
        gold_matrix = get_ner_BMES(golden_list)
        pred_matrix = get_ner_BMES(predict_list)
        right_ner = list(set(gold_matrix).intersection(set(pred_matrix)))
        
        # Update overall statistics
        golden_full += gold_matrix
        predict_full += pred_matrix
        right_full += right_ner
        
        # Update per-type statistics
        for entity in gold_matrix:
            entity_type = entity.split('[')[0]
            if not entity_type:  # Skip empty entity types
                print(f"Warning: Empty entity type found in gold matrix, entity: {entity}")
                continue
            if entity_type not in type_stats:
                type_stats[entity_type] = {
                    'golden_num': 0,
                    'predict_num': 0,
                    'right_num': 0
                }
            type_stats[entity_type]['golden_num'] += 1
        
        for entity in pred_matrix:
            entity_type = entity.split('[')[0]
            if not entity_type:  # Skip empty entity types
                print(f"Warning: Empty entity type found in pred matrix, entity: {entity}")
                continue
            if entity_type not in type_stats:
                type_stats[entity_type] = {
                    'golden_num': 0,
                    'predict_num': 0,
                    'right_num': 0
                }
            type_stats[entity_type]['predict_num'] += 1
        
        for entity in right_ner:
            entity_type = entity.split('[')[0]
            if not entity_type:  # Skip empty entity types
                print(f"Warning: Empty entity type found in right_ner, entity: {entity}")
                continue
            if entity_type not in type_stats:
                type_stats[entity_type] = {
                    'golden_num': 0,
                    'predict_num': 0,
                    'right_num': 0
                }
            type_stats[entity_type]['right_num'] += 1
    
    # Calculate overall scores
    right_num = len(right_full)
    golden_num = len(golden_full)
    predict_num = len(predict_full)

    if predict_num == 0:
        precision = -1
    else:
        precision = (right_num+0.0)/predict_num
    
    if golden_num == 0:
        recall = -1
    else:
        recall = (right_num+0.0)/golden_num
    
    if (precision == -1) or (recall == -1) or (precision+recall) <= 0.:
        f_measure = -1
    else:
        f_measure = 2*precision*recall/(precision+recall)

    # Calculate per-type scores
    type_scores = {}
    for entity_type in entity_types:
        if not entity_type:  # Skip empty entity types
            continue
        stats = type_stats[entity_type]
        if stats['predict_num'] == 0:
            p = -1
        else:
            p = (stats['right_num']+0.0)/stats['predict_num']
        
        if stats['golden_num'] == 0:
            r = -1
        else:
            r = (stats['right_num']+0.0)/stats['golden_num']
        
        if (p == -1) or (r == -1) or (p+r) <= 0.:
            f = -1
        else:
            f = 2*p*r/(p+r)
        
        type_scores[entity_type] = {
            'precision': p,
            'recall': r,
            'f1': f,
            'golden_num': stats['golden_num'],
            'predict_num': stats['predict_num'],
            'right_num': stats['right_num']
        }

    return precision, recall, f_measure, (golden_num, predict_num, right_num), type_scores


def reverse_style(input_string):
    target_position = input_string.index('[')
    input_len = len(input_string)
    output_string = input_string[target_position:input_len] + input_string[0:target_position]
    return output_string


def get_ner_BMES(label_list):
    list_len = len(label_list)
    begin_label = 'B-'
    end_label = 'E-'
    single_label = 'S-'
    whole_tag = ''
    index_tag = ''
    tag_list = []
    stand_matrix = []
    for i in range(0, list_len):
        current_label = label_list[i].upper()
        if begin_label in current_label:
            if index_tag != '':
                tag_list.append(whole_tag + ',' + str(i-1))
            whole_tag = current_label.replace(begin_label,"",1) +'[' +str(i)
            index_tag = current_label.replace(begin_label,"",1)

        elif single_label in current_label:
            if index_tag != '':
                tag_list.append(whole_tag + ',' + str(i-1))
            whole_tag = current_label.replace(single_label,"",1) +'[' +str(i)
            tag_list.append(whole_tag)
            whole_tag = ""
            index_tag = ""
        
        elif end_label in current_label:
            if index_tag != '':
                tag_list.append(whole_tag +',' + str(i))
            whole_tag = ''
            index_tag = ''
        
        else:
            continue

    if (whole_tag != '') & (index_tag != ''):
        tag_list.append(whole_tag)
    tag_list_len = len(tag_list)

    for i in range(0, tag_list_len):
        if  len(tag_list[i]) > 0:
            tag_list[i] = tag_list[i]+ ']'
            insert_list = reverse_style(tag_list[i])
            stand_matrix.append(insert_list)

    return stand_matrix
