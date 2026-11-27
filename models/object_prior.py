import re

import torch
import torch.nn as nn
import torch.nn.functional as F


class CommonPrior(nn.Module):
    def __init__(self, in_channels=320, hidden_dim=512, tau_init=5.0, tau_min=0.5, anneal_rate=0.99):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels * 4, hidden_dim, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, 1, 3, padding=1),
        )
        self.tau = tau_init
        self.tau_min = tau_min
        self.anneal_rate = anneal_rate

    def gumbel_sigmoid(self, logits, tau=1.0, hard=False, eps=1e-10, threshold=0.9):
        u = torch.rand_like(logits)
        g = -torch.log(-torch.log(u + eps) + eps)
        y = torch.sigmoid((logits + g) / tau)
        if hard:
            y_hard = (y > threshold).to(y.dtype)
            y = y_hard + (y - y.detach())
        return y

    def forward(self, z_hat, z_hat_cor, hard=False, threshold=0.9, deterministic=False):
        if z_hat.shape[2:] != z_hat_cor.shape[2:]:
            z_hat = F.interpolate(z_hat, size=z_hat_cor.shape[2:], mode="nearest")
        diff = torch.abs(z_hat - z_hat_cor)
        prod = z_hat * z_hat_cor
        features = torch.cat([z_hat, z_hat_cor, diff, prod], dim=1)
        logits = self.conv(features)
        if deterministic:
            mask = torch.sigmoid(logits / self.tau)
            if hard:
                mask = (mask > threshold).to(mask.dtype)
        else:
            mask = self.gumbel_sigmoid(logits, tau=self.tau, hard=hard, threshold=threshold)
        return mask[:, 0, :, :]

    def anneal_tau(self):
        self.tau = max(self.tau * self.anneal_rate, self.tau_min)


class MaskedObjectPredictor(nn.Module):
    def __init__(self, tokenizer, text_encoder, vocab, nhead=4, num_layers=2):
        super().__init__()
        self.vocab = vocab
        self.num_classes = len(vocab)
        self.tokenizer = tokenizer
        self.text_encoder = text_encoder

        special_tokens = {"additional_special_tokens": ["[MASK]"]}
        num_added = self.tokenizer.add_special_tokens(special_tokens)
        if num_added > 0:
            self.text_encoder.resize_token_embeddings(len(self.tokenizer))

        text_hidden = self.text_encoder.config.hidden_size
        self.mask_encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 128),
            nn.ReLU(),
        )
        fusion_dim = text_hidden + 128
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=fusion_dim,
            nhead=nhead,
            dim_feedforward=512,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Linear(fusion_dim, self.num_classes)

    def forward(self, sentences_mask, binary_masks, mask_labels=None):
        device = binary_masks.device
        batch_size = len(sentences_mask)
        enc_mask = self.tokenizer(
            sentences_mask,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(device)
        text_outputs = self.text_encoder(**enc_mask)
        hidden_states = text_outputs.last_hidden_state

        mask_token_id = self.tokenizer.convert_tokens_to_ids("[MASK]")
        mask_positions = enc_mask["input_ids"] == mask_token_id
        mask_feats_batch = self.mask_encoder(binary_masks.unsqueeze(1).float())

        logits_list = []
        labels_list = []
        total_logits = []
        total_labels = []

        for i in range(batch_size):
            pos = mask_positions[i].nonzero(as_tuple=True)[0]
            sentence_logits = []
            sentence_labels = []
            for j, p in enumerate(pos):
                left = max(0, int(p) - 2)
                right = min(hidden_states.size(1), int(p) + 3)
                context_vec = hidden_states[i, left:right].mean(dim=0)
                fused = torch.cat([context_vec, mask_feats_batch[i]], dim=-1)
                fused = fused.unsqueeze(0).unsqueeze(0)
                transformed = self.transformer_encoder(fused).squeeze(0).squeeze(0)
                logit = self.classifier(transformed)
                sentence_logits.append(logit)
                total_logits.append(logit)
                if mask_labels is not None and j < len(mask_labels[i]):
                    label = mask_labels[i][j]
                    sentence_labels.append(label)
                    total_labels.append(label)

            if sentence_logits:
                logits_list.append(torch.stack(sentence_logits))
            else:
                logits_list.append(torch.empty(0, self.num_classes, device=device))

            if mask_labels is not None:
                labels_list.append(torch.tensor(sentence_labels, dtype=torch.long, device=device))

        if mask_labels is not None and total_logits:
            total_logits_tensor = torch.stack(total_logits)
            total_labels_tensor = torch.tensor(total_labels, dtype=torch.long, device=device)
            loss = F.cross_entropy(total_logits_tensor, total_labels_tensor)
        else:
            loss = binary_masks.new_zeros(())

        return loss, logits_list, labels_list


def configure_city_auxiliary_head(predictor, dataset_name):
    if dataset_name == "Cityscape":
        predictor.mask_encoder[-1] = nn.LeakyReLU(negative_slope=0.01)


def mask_objects_in_sentence(sentence, vocab):
    sentence_lower = sentence.lower()
    masked_sentence = sentence
    mask_labels = []
    matches = []
    for i, word in enumerate(vocab):
        word = word.lower().strip()
        if not word:
            continue
        pattern = r"\b" + re.escape(word) + r"\b"
        for m in re.finditer(pattern, sentence_lower):
            matches.append((m.start(), m.end(), i))

    matches = sorted(matches, key=lambda x: x[0], reverse=True)
    for start, end, idx in matches:
        masked_sentence = masked_sentence[:start] + "[MASK]" + masked_sentence[end:]
        mask_labels.append(idx)
    return masked_sentence, mask_labels


def mask_objects_in_sentences(sentences, vocab):
    masked_sentences = []
    mask_labels_list = []
    for sentence in sentences:
        masked_sentence, mask_labels = mask_objects_in_sentence(sentence, vocab)
        masked_sentences.append(masked_sentence)
        mask_labels_list.append(mask_labels)
    return masked_sentences, mask_labels_list
