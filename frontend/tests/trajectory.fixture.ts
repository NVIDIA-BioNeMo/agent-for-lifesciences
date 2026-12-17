/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// A tiny MD trajectory written by MDTraj (not by hand): the first three
// residues of Trp-cage (1L2Y model 1, 56 atoms) and three frames, each
// shifted 0.5 A further along x, y and z. See services/md/tests/1l2y_model1.pdb.
export const TOPOLOGY_PDB = "ATOM      1  N   ASN A   1      -8.901   4.127  -0.555  1.00  0.00           N  \nATOM      2  CA  ASN A   1      -8.608   3.135  -1.618  1.00  0.00           C  \nATOM      3  C   ASN A   1      -7.117   2.964  -1.897  1.00  0.00           C  \nATOM      4  O   ASN A   1      -6.634   1.849  -1.758  1.00  0.00           O  \nATOM      5  CB  ASN A   1      -9.437   3.396  -2.889  1.00  0.00           C  \nATOM      6  CG  ASN A   1     -10.915   3.130  -2.611  1.00  0.00           C  \nATOM      7  OD1 ASN A   1     -11.269   2.700  -1.524  1.00  0.00           O  \nATOM      8  ND2 ASN A   1     -11.806   3.406  -3.543  1.00  0.00           N  \nATOM      9  H   ASN A   1      -8.330   3.957   0.261  1.00  0.00           H  \nATOM     10  H2  ASN A   1      -8.740   5.068  -0.889  1.00  0.00           H  \nATOM     11  H3  ASN A   1      -9.877   4.041  -0.293  1.00  0.00           H  \nATOM     12  HA  ASN A   1      -8.930   2.162  -1.239  1.00  0.00           H  \nATOM     13  HB2 ASN A   1      -9.310   4.417  -3.193  1.00  0.00           H  \nATOM     14  HB3 ASN A   1      -9.108   2.719  -3.679  1.00  0.00           H  \nATOM     15 HD21 ASN A   1     -11.572   3.791  -4.444  1.00  0.00           H  \nATOM     16 HD22 ASN A   1     -12.757   3.183  -3.294  1.00  0.00           H  \nATOM     17  N   LEU A   2      -6.379   4.031  -2.228  1.00  0.00           N  \nATOM     18  CA  LEU A   2      -4.923   4.002  -2.452  1.00  0.00           C  \nATOM     19  C   LEU A   2      -4.136   3.187  -1.404  1.00  0.00           C  \nATOM     20  O   LEU A   2      -3.391   2.274  -1.760  1.00  0.00           O  \nATOM     21  CB  LEU A   2      -4.411   5.450  -2.619  1.00  0.00           C  \nATOM     22  CG  LEU A   2      -4.795   6.450  -1.495  1.00  0.00           C  \nATOM     23  CD1 LEU A   2      -3.612   6.803  -0.599  1.00  0.00           C  \nATOM     24  CD2 LEU A   2      -5.351   7.748  -2.084  1.00  0.00           C  \nATOM     25  H   LEU A   2      -6.821   4.923  -2.394  1.00  0.00           H  \nATOM     26  HA  LEU A   2      -4.750   3.494  -3.403  1.00  0.00           H  \nATOM     27  HB2 LEU A   2      -3.340   5.414  -2.672  1.00  0.00           H  \nATOM     28  HB3 LEU A   2      -4.813   5.817  -3.564  1.00  0.00           H  \nATOM     29  HG  LEU A   2      -5.568   6.022  -0.858  1.00  0.00           H  \nATOM     30 HD11 LEU A   2      -3.207   5.905  -0.146  1.00  0.00           H  \nATOM     31 HD12 LEU A   2      -2.841   7.304  -1.183  1.00  0.00           H  \nATOM     32 HD13 LEU A   2      -3.929   7.477   0.197  1.00  0.00           H  \nATOM     33 HD21 LEU A   2      -4.607   8.209  -2.736  1.00  0.00           H  \nATOM     34 HD22 LEU A   2      -6.255   7.544  -2.657  1.00  0.00           H  \nATOM     35 HD23 LEU A   2      -5.592   8.445  -1.281  1.00  0.00           H  \nATOM     36  N   TYR A   3      -4.354   3.455  -0.111  1.00  0.00           N  \nATOM     37  CA  TYR A   3      -3.690   2.738   0.981  1.00  0.00           C  \nATOM     38  C   TYR A   3      -4.102   1.256   1.074  1.00  0.00           C  \nATOM     39  O   TYR A   3      -3.291   0.409   1.442  1.00  0.00           O  \nATOM     40  CB  TYR A   3      -3.964   3.472   2.302  1.00  0.00           C  \nATOM     41  CG  TYR A   3      -2.824   3.339   3.290  1.00  0.00           C  \nATOM     42  CD1 TYR A   3      -2.746   2.217   4.138  1.00  0.00           C  \nATOM     43  CD2 TYR A   3      -1.820   4.326   3.332  1.00  0.00           C  \nATOM     44  CE1 TYR A   3      -1.657   2.076   5.018  1.00  0.00           C  \nATOM     45  CE2 TYR A   3      -0.725   4.185   4.205  1.00  0.00           C  \nATOM     46  CZ  TYR A   3      -0.639   3.053   5.043  1.00  0.00           C  \nATOM     47  OH  TYR A   3       0.433   2.881   5.861  1.00  0.00           O  \nATOM     48  H   TYR A   3      -4.934   4.245   0.120  1.00  0.00           H  \nATOM     49  HA  TYR A   3      -2.615   2.768   0.796  1.00  0.00           H  \nATOM     50  HB2 TYR A   3      -4.117   4.513   2.091  1.00  0.00           H  \nATOM     51  HB3 TYR A   3      -4.886   3.096   2.750  1.00  0.00           H  \nATOM     52  HD1 TYR A   3      -3.513   1.456   4.101  1.00  0.00           H  \nATOM     53  HD2 TYR A   3      -1.877   5.200   2.695  1.00  0.00           H  \nATOM     54  HE1 TYR A   3      -1.576   1.221   5.669  1.00  0.00           H  \nATOM     55  HE2 TYR A   3       0.033   4.952   4.233  1.00  0.00           H  \nATOM     56  HH  TYR A   3       1.187   3.395   5.567  1.00  0.00           H  \nTER      57      TYR A   3\nEND\n";

export const DCD_BASE64 =
  "VAAAAENPUkQDAAAAAAAAAAEAAAADAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
  "AAAAAAAAAAAAGAAAAFQAAACkAAAAAgAAAENyZWF0ZWQgYnkgRENEIHBsdWdpbgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
  "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAUkVNQVJLUyBDcmVhdGVkIDMwIE9jdG9iZXIsIDIwMjYgYXQgMjA6MzAALBuK" +
  "egAAuJ80VU9kAABgvE1oT2QAABCU8guKegAAcSb7VE9kAACkAAAABAAAADgAAAAEAAAA4AAAAH9qDsFeugnBd77jwLpJ1MD0/RbB" +
  "2KMuwdJNNMFh5TzBrkcFwQrXC8ExCB7BSOEOwcL1FMFeuhHB6SY5wawcTMHEIMzAN4mdwB1ahMAlBlnA6iaNwKRwmcACK2fAZDur" +
  "wKJF2sAAAJjAj8JVwBgEmsAOLbLAfD9NwPLSNcC8dHvAi2yTwPYoyMCq8bLA+FOLwPUobMCWQ4PAv59SwC2yfcBrvDTAd74vwML1" +
  "6L+UGNS/mZk5v4GVI78tst0+VOOdwClcJ8B3voPAHFqcwP7UYMCKQfC/XrrJvwIrBz2e75c/4AAAAOAAAABiEIRA1qNIQC6yPUAI" +
  "rOw/EFhZQOtRSEDNzCxA6PtZQH0/fUAOLaJA30+BQDVeCkARWI1AGAQuQL6fckBGtktA9P2AQGIQgEDO90tAOIkRQGdmrkBmZs5A" +
  "LbLZQJ7v90A3iZ1As51fQH0/rUDeJLpAObTAQML1vEBfuulAlUPvQBFYA0FzaPFAuB4HQbgeXUBkOy9Am8SgP3Jo0T5ANV5ALbJV" +
  "QFTjDUCXbopAL90EQIXrhUBaZENATmI4QArXh0DqJjFAf2qQQN0kRkA2Xro/ZmamQLtJnD/Jdp5ArkdZQOAAAADgAAAAexQOv6Aa" +
  "z7/m0PK/JAbhv2DlOMCgGifAbxLDv4PAYsDLoYU+gZVjvxkElr6Nl56/HFpMwL10a8BANY7A5tBSwI2XDsCR7RzARrazv65H4b+y" +
  "nSfAKVy/vxBYGb9BYAXATDcZwMDKWcAMAivAlBhkwOOlW78GgRW+i2yXv166ST6gGi/ASgwqwM73o7/4U+O90SJ7P9V4iT90k7g/" +
  "+FMTQFyPUkB/aoRAfT9VQHWToEBcj4ZAQmChQFCNu0CQwvU9qMZLP/HSBUAAADBAZTuDQOF6LEBzaLVAvHSHQN0kskDgAAAA4AAA" +
  "AH9qBsFeugHBd77TwLpJxMD0/Q7B2KMmwdNNLMFh5TTBXI/6wArXA8ExCBbBSOEGwcL1DMFeugnB6iYxwawcRMHEILzAN4mNwDm0" +
  "aMAkBjnA0k16wKRwicACK0fAZDubwKJFysAAAIjAjsI1wBgEisAOLaLAfD8twPLSFcC8dFvAi2yDwPYouMCq8aLA8Kd2wPUoTMAq" +
  "h2bAvp8ywC2yXcBrvBTAd74PwML1qL+UGJS/ZGZmvgRWDr4W2W4/VOONwClcB8DufGfAHFqMwP7UQMCKQbC/XrqJv7ByCD+d79c/" +
  "4AAAAOAAAABiEJRA16NoQC6yXUAEVhZAEVh5QOxRaEDOzExA6Pt5QL+fjkAOLbJA4E+RQDZeKkARWJ1AGQROQN9PiUBGtmtA9P2Q" +
  "QGMQkEDP92tAOIkxQGdmvkBmZt5ALbLpQM/3A0E3ia1As51/QH4/vUDeJMpAObTQQMP1zEBfuvlAlUP/QBFYC0E6tABBuB4PQbge" +
  "fUBkO09Am8TgPzq0aD9ANX5ALrJ1QFTjLUCYbppAMN0kQIbrlUBaZGNATmJYQArXl0DqJlFAfmqgQN4kZkA2Xvo/Zma2QLtJ3D/I" +
  "dq5Ar0d5QOAAAADgAAAArkdhvaAaj7/m0LK/JQahv2DlGMCgGgfAbxKDv4LAQsDl0EI/AivHvs/3Uz4aLz2/HFoswLx0S8B/anzA" +
  "5dAywBsv3b8i2/m/jWxnv65Hob+znQfAUrh+v4PAyr2DwMq/mG7yv8DKOcAMAgvAlBhEwMZLt759P7U+Ftkuv5huMj+gGg/ASgwK" +
  "wJ3vR78DK8c+aZG9P9V4yT90k/g/+FMzQFyPckB/apRAfj91QHWTsEBdj5ZAQmCxQFCNy0BSuB4/VOOlP/HSJUABAFBAZTuTQOF6" +
  "TEBzaMVAvXSXQN0kwkDgAAAA4AAAAP7U/MC8dPPAd77DwLpJtMD0/QbB16MewdJNJMFg5SzBXI/qwBSu98AxCA7Bj8L9wML1BMFe" +
  "ugHB6SYpwawcPMHEIKzAbxJ7wDq0SMAlBhnA001awEjhcsACKyfAZDuLwKFFusAAAHDAj8IVwDEIdMAPLZLAfT8NwOSl67+8dDvA" +
  "F9lmwPYoqMCq8ZLA8KdWwPYoLMArh0bAv58SwC6yPcDWeOm/7nzfv4TrUb8nMSi/zsyMPv7UuD6LbLc/qMZ7wFK4zr/ufEfAObR4" +
  "wP7UIMATg2C/vHQTv1g5hD/O9wtA4AAAAOAAAABjEKRA61GEQC2yfUAEVjZACKyMQPYohEDNzGxA9P2MQL6fnkAPLcJA4E+hQDVe" +
  "SkAQWK1AGARuQN9PmUAj24VA9P2gQGMQoEDn+4VAN4lRQGdmzkBmZu5ALrL5QM/3C0E3ib1A2c6PQH4/zUDeJNpAObTgQMP13EAw" +
  "3QRBy6EHQRFYE0E6tAhBuR4XQVyPjkBkO29ATmIQQB1atD+gGo9AFtmKQFTjTUCXbqpAL91EQIbrpUAtsoFATmJ4QArXp0DqJnFA" +
  "f2qwQG4Sg0AbLx1AZmbGQN0kDkDJdr5A16OMQOAAAADgAAAACtfjPj81Hr/MoWW/SQxCv8DK8b9ANc6/3SQGv4PAIsBzaKE/+lPj" +
  "PfT9ND9nvHS+HVoMwL10K8CAalzA5tASwBsvnb8i27m/GNnOvlyPQr9mO8+/onD9vuBPzT6DwIq/mG6yv8DKGcAYBNa/lBgkwHRo" +
  "ET6+n1o/WGQ7vkw3mT9BNd6/lRjUvzjfj76BlWM/aJH9P2q8BEC6SRxA91NTQK5HiUCAaqRAvp+KQHWTwEBcj6ZAQmDBQFCN20Ap" +
  "XI8/VOPlP/LSRUAAAHBAZDujQOB6bEB0aNVAvHSnQN4k0kDgAAAA";

export const ATOMS = 56;
export const FRAMES = 3;
