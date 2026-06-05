# Synchronization Audit

This document provides the UI synchronization anchors used to compute the constant replay-frame offset for each retained match. 

## Summary

| Item | Value |
|---|---:|
| Retained matches audited | 239 |
| Synchronization anchors per retained match | 1 |
| Excluded or missing matches | 2 |
| Replay/state time base | 23.81 FPS |
| Offset model | Constant replay-frame offset |

Each retained match is synchronized using single UI value-change anchor from the legacy logs to determine the constant replay-frame offset.

## Retained Match Synchronization Audit

| Match | Sync anchors | Anchor time (s) | Replay frame | UI race | UI change | Supply change | Computed offset | Applied offset | Status |
|---|---:|---:|---:|---|---|---|---:|---:|---|
| match_001 | 1 | 28.56 | 755 | terran | 6->7 | 12->14 | 74.986 | 79 | retained |
| match_002 | 1 | 41.62 | 1055 | protoss | 7->8 | 14->16 | 64.028 | 68 | retained |
| match_003 | 1 | 23.12 | 625 | zerg | 6->7 | 12->14 | 74.513 | 79 | retained |
| match_004 | 1 | 23.928 | 601 | zerg | 6->7 | 12->14 | 31.274 | 35 | retained |
| match_005 | 1 | 25.36 | 667 | protoss | 6->7 | 12->14 | 63.178 | 67 | retained |
| match_006 | 1 | 22.29 | 577 | zerg | 6->7 | 12->14 | 46.275 | 50 | retained |
| match_007 | 1 | 33.32 | 821 | zerg | 7->8 | 14->16 | 27.651 | 32 | retained |
| match_008 | 1 | 24.127 | 605 | zerg | 6->7 | 12->14 | 30.536 | 35 | retained |
| match_009 | 1 | 37.384 | 973 | terran | 7->8 | 14->16 | 82.887 | 87 | retained |
| match_010 | 1 | 23.593 | 649 | protoss | 6->7 | 12->14 | 87.251 | 91 | retained |
| match_011 | 1 | 31.578 | 807 | zerg | 7->8 | 14->16 | 55.128 | 59 | retained |
| match_012 | 1 | 34.52 | 873 | zerg | 7->8 | 14->16 | 51.079 | 55 | retained |
| match_013 | 1 | 24.32 | 685 | protoss | 6->7 | 12->14 | 105.941 | 110 | retained |
| match_014 | 1 | 21.827 | 591 | zerg | 6->7 | 12->14 | 71.299 | 75 | retained |
| match_015 | 1 | 31.88 | 855 | zerg | 7->8 | 14->16 | 95.937 | 100 | retained |
| match_016 | 1 | 32.89 | 867 | zerg | 7->8 | 14->16 | 83.889 | 88 | retained |
| match_017 | 1 | 24.859 | 653 | zerg | 6->7 | 12->14 | 61.107 | 65 | retained |
| match_018 | 1 | 38.08 | 983 | terran | 7->8 | 14->16 | 76.315 | 80 | retained |
| match_019 | 1 | 21.158 | 573 | zerg | 6->7 | 12->14 | 69.228 | 73 | retained |
| match_020 | 1 | 26.222 | 689 | terran | 6->7 | 12->14 | 64.654 | 69 | retained |
| match_021 | 1 | 25.2 | 671 | terran | 6->7 | 12->14 | 70.988 | 75 | retained |
| match_022 | 1 | 32.247 | 833 | zerg | 7->8 | 14->16 | 65.199 | 69 | retained |
| match_023 | 1 | 25.615 | 671 | protoss | 6->7 | 12->14 | 61.107 | 65 | retained |
| match_024 | 1 | 21.86 | 581 | zerg | 6->7 | 12->14 | 60.513 | 65 | retained |
| match_025 | 1 | 23.36 | 609 | zerg | 6->7 | 12->14 | 52.798 | 57 | retained |
| match_026 | 1 | 21.44 | 569 | zerg | 6->7 | 12->14 | 58.514 | 63 | retained |
| match_027 | 1 | 20.691 | 547 | zerg | 6->7 | 12->14 | 54.347 | 58 | retained |
| match_028 | 1 | 21.92 | 545 | zerg | 6->7 | 12->14 | 23.085 | 27 | retained |
| match_029 | 1 | 13.627 | 395 | terran | 5->6 | 10->12 | 70.541 | 75 | retained |
| match_030 | 1 | 20.8 | 551 | zerg | 6->7 | 12->14 | 55.752 | 60 | retained |
| match_031 | 1 | 20.52 | 553 | zerg | 6->7 | 12->14 | 64.419 | 68 | retained |
| match_032 | 1 | 26.756 | 697 | terran | 6->7 | 12->14 | 59.94 | 64 | retained |
| match_033 | 1 | 33.486 | 861 | zerg | 7->8 | 14->16 | 63.698 | 68 | retained |
| match_034 | 1 | 26.654 | 685 | protoss | 6->7 | 12->14 | 50.368 | 54 | retained |
| match_035 | 1 | 25.228 | 659 | terran | 6->7 | 12->14 | 58.321 | 62 | retained |
| match_036 | 1 | 25.455 | 661 | protoss | 6->7 | 12->14 | 54.916 | 59 | retained |
| match_037 | 1 | 38.816 | 1007 | terran | 7->8 | 14->16 | 82.791 | 87 | retained |
| match_038 | 1 | 25 | 649 | protoss | 6->7 | 12->14 | 53.75 | 58 | retained |
| match_039 | 1 | 27.6 | 717 | terran | 6->7 | 12->14 | 59.844 | 64 | retained |
| match_040 | 1 | 31.44 | 807 | zerg | 7->8 | 14->16 | 58.414 | 62 | retained |
| match_041 | 1 | 27.254 | 713 | terran | 6->7 | 12->14 | 64.082 | 68 | retained |
| match_042 | 1 | 31.32 | 827 | zerg | 7->8 | 14->16 | 81.271 | 85 | retained |
| match_043 | 1 | 25.12 | 689 | terran | 6->7 | 12->14 | 90.893 | 95 | retained |
| match_044 | 1 | 21.327 | 585 | zerg | 6->7 | 12->14 | 77.204 | 81 | retained |
| match_045 | 1 | 21.76 | 599 | zerg | 6->7 | 12->14 | 80.894 | 85 | retained |
| match_046 | 1 | 22.36 | 617 | zerg | 6->7 | 12->14 | 84.608 | 89 | retained |
| match_047 | 1 | 36.956 | 965 | terran | 7->8 | 14->16 | 85.078 | 89 | retained |
| match_048 | 1 | 31.488 | 843 | zerg | 7->8 | 14->16 | 93.271 | 97 | retained |
| match_049 | 1 | 25.254 | 689 | terran | 6->7 | 12->14 | 87.702 | 92 | retained |
| match_050 | 1 | 39.814 | 1013 | terran | 7->8 | 14->16 | 65.029 | 69 | retained |
| match_051 | 1 | 21.896 | 573 | zerg | 6->7 | 12->14 | 51.656 | 56 | retained |
| match_052 | 1 | 22.89 | 605 | zerg | 6->7 | 12->14 | 59.989 | 64 | retained |
| match_053 | 1 | 25 | 657 | zerg | 6->7 | 12->14 | 61.75 | 66 | retained |
| match_054 | 1 | 26.956 | 689 | terran | 6->7 | 12->14 | 47.178 | 51 | retained |
| match_055 | 1 | 33.121 | 845 | zerg | 7->8 | 14->16 | 56.389 | 60 | retained |
| match_056 | 1 | 26.44 | 689 | terran | 6->7 | 12->14 | 59.464 | 63 | retained |
| match_057 | 1 | 32.32 | 819 | zerg | 7->8 | 14->16 | 49.461 | 53 | retained |
| match_058 | 1 | 27.16 | 691 | terran | 6->7 | 12->14 | 44.32 | 48 | retained |
| match_059 | 1 | 22.415 | 599 | zerg | 6->7 | 12->14 | 65.299 | 69 | retained |
| match_060 | 1 | 27.48 | 709 | terran | 6->7 | 12->14 | 54.701 | 59 | retained |
| match_061 | 1 | 31.84 | 813 | zerg | 7->8 | 14->16 | 54.89 | 59 | retained |
| match_062 | 1 | 14.08 | 375 | zerg | 5->6 | 10->12 | 39.755 | 44 | retained |
| match_063 | 1 | 25.6 | 661 | protoss | 6->7 | 12->14 | 51.464 | 55 | retained |
| match_064 | 1 | 20.357 | 547 | zerg | 6->7 | 12->14 | 62.3 | 66 | retained |
| match_065 | 1 | 32.2 | 849 | zerg | 7->8 | 14->16 | 82.318 | 86 | retained |
| match_066 | 1 | 22.759 | 639 | zerg | 6->7 | 12->14 | 97.108 | 101 | retained |
| match_067 | 1 | 38.48 | 997 | terran | 7->8 | 14->16 | 80.791 | 85 | retained |
| match_068 | 1 | 20.093 | 543 | zerg | 6->7 | 12->14 | 64.586 | 69 | retained |
| match_069 | 1 | 21.73 | 599 | zerg | 6->7 | 12->14 | 81.609 | 86 | retained |
| match_070 | 1 | 22.821 | 611 | zerg | 6->7 | 12->14 | 67.632 | 72 | retained |
| match_071 | 1 | 21.24 | 579 | zerg | 6->7 | 12->14 | 73.276 | 77 | retained |
| match_072 | 1 | 25.04 | 679 | protoss | 6->7 | 12->14 | 82.798 | 87 | retained |
| match_073 | 1 | 26.317 | 707 | terran | 6->7 | 12->14 | 80.392 | 84 | retained |
| match_074 | 1 | 38.32 | 995 | terran | 7->8 | 14->16 | 82.601 | 87 | retained |
| match_075 | 1 | 33.112 | 861 | zerg | 7->8 | 14->16 | 72.603 | 77 | retained |
| match_076 | 1 | 26.8 | 709 | protoss | 6->7 | 12->14 | 70.892 | 75 | retained |
| match_077 | 1 | 23.44 | 611 | zerg | 6->7 | 12->14 | 52.894 | 57 | retained |
| match_078 | 1 | 24.68 | 671 | zerg | 6->7 | 12->14 | 83.369 | 87 | retained |
| match_079 | 1 | 32.415 | 845 | zerg | 7->8 | 14->16 | 73.199 | 77 | retained |
| match_080 | 1 | 23.92 | 641 | zerg | 6->7 | 12->14 | 71.465 | 75 | retained |
| match_081 | 1 | 20.963 | 573 | zerg | 6->7 | 12->14 | 73.871 | 78 | retained |
| match_082 | 1 | 25.6 | 677 | protoss | 6->7 | 12->14 | 67.464 | 71 | retained |
| match_083 | 1 | 20.88 | 577 | zerg | 6->7 | 12->14 | 79.847 | 84 | retained |
| match_084 | 1 | 31.589 | 835 | zerg | 7->8 | 14->16 | 82.866 | 87 | retained |
| match_085 | 1 | 22.12 | 571 | zerg | 6->7 | 12->14 | 44.323 | 48 | retained |
| match_086 | 1 | 36.653 | 975 | terran | 7->8 | 14->16 | 102.292 | 106 | retained |
| match_087 | 1 | 31.109 | 809 | zerg | 7->8 | 14->16 | 68.295 | 72 | retained |
| match_088 | 1 | 24.84 | 661 | terran | 6->7 | 12->14 | 69.56 | 74 | retained |
| match_089 | 1 | 30.823 | 823 | zerg | 7->8 | 14->16 | 89.104 | 93 | retained |
| match_090 | 1 | 25.962 | 683 | protoss | 6->7 | 12->14 | 64.845 | 69 | retained |
| match_091 | 1 | 39.419 | 983 | terran | 7->8 | 14->16 | 44.434 | 48 | retained |
| match_092 | 1 | 21.095 | 587 | zerg | 6->7 | 12->14 | 84.728 | 89 | retained |
| match_093 | 1 | 38.84 | 991 | terran | 7->8 | 14->16 | 66.22 | 70 | retained |
| match_094 | 1 | 20.64 | 565 | zerg | 6->7 | 12->14 | 73.562 | 78 | retained |
| match_095 | 1 | 11.929 | 361 | protoss | 5->6 | 10->12 | 76.971 | 81 | retained |
| match_096 | 1 | 27 | 725 | terran | 6->7 | 12->14 | 82.13 | 86 | retained |
| match_097 | 1 | 19.361 | 537 | zerg | 6->7 | 12->14 | 76.015 | 80 | retained |
| match_098 | 1 | 36.72 | 949 | protoss | 7->8 | 14->16 | 74.697 | 79 | retained |
| match_099 | 1 | 24.696 | 655 | protoss | 6->7 | 12->14 | 66.988 | 71 | retained |
| match_100 | 1 | 37.52 | 973 | protoss | 7->8 | 14->16 | 79.649 | 84 | retained |
| match_101 | 1 | 32.522 | 845 | zerg | 7->8 | 14->16 | 70.651 | 75 | retained |
| match_102 | 1 | 31.2 | 813 | zerg | 7->8 | 14->16 | 70.128 | 74 | retained |
| match_103 | 1 | 29.36 | 793 | zerg | 7->8 | 14->16 | 93.938 | 98 | retained |
| match_104 | 1 | 20.46 | 565 | zerg | 6->7 | 12->14 | 77.847 | 82 | retained |
| match_105 | 1 | 22.929 | 623 | zerg | 6->7 | 12->14 | 77.061 | 81 | retained |
| match_106 | 1 | 39.618 | 1029 | protoss | 7->8 | 14->16 | 85.695 | 90 | retained |
| match_107 | 1 | 19.564 | 587 | zerg | 6->7 | 12->14 | 121.181 | 125 | retained |
| match_108 | 1 | 39.784 | 1011 | protoss | 7->8 | 14->16 | 63.743 | 68 | retained |
| match_109 | 1 | 21.68 | 595 | zerg | 6->7 | 12->14 | 78.799 | 83 | retained |
| match_110 | 1 | 23.694 | 639 | zerg | 6->7 | 12->14 | 74.846 | 79 | retained |
| match_111 | 1 | 20.727 | 599 | zerg | 6->7 | 12->14 | 105.49 | 109 | retained |
| match_112 | 1 | 25.527 | 697 | terran | 6->7 | 12->14 | 89.202 | 93 | retained |
| match_113 | 1 | 37.857 | 973 | terran | 7->8 | 14->16 | 71.625 | 76 | retained |
| match_114 | 1 | 25.08 | 693 | terran | 6->7 | 12->14 | 95.845 | 100 | retained |
| match_115 | 1 | 32.52 | 845 | zerg | 7->8 | 14->16 | 70.699 | 75 | retained |
| match_116 | 1 | 39.055 | 1011 | terran | 7->8 | 14->16 | 81.1 | 85 | retained |
| match_117 | 1 | 38.2 | 979 | terran | 7->8 | 14->16 | 69.458 | 73 | retained |
| match_118 | 1 | 25.44 | 675 | terran | 6->7 | 12->14 | 69.274 | 73 | retained |
| match_119 | 1 | 24.92 | 673 | terran | 6->7 | 12->14 | 79.655 | 84 | retained |
| match_120 | 1 | 38.517 | 987 | protoss | 7->8 | 14->16 | 69.91 | 74 | retained |
| match_121 | 1 | 24.92 | 693 | terran | 6->7 | 12->14 | 99.655 | 104 | retained |
| match_122 | 1 | 26.96 | 719 | terran | 6->7 | 12->14 | 77.082 | 81 | retained |
| match_123 | 1 | 26.654 | 705 | terran | 6->7 | 12->14 | 70.368 | 74 | retained |
| match_124 | 1 | 25.526 | 681 | terran | 6->7 | 12->14 | 73.226 | 77 | retained |
| match_125 | 1 | 31.48 | 841 | zerg | 7->8 | 14->16 | 91.461 | 95 | retained |
| match_126 | 1 | 38.856 | 997 | protoss | 7->8 | 14->16 | 71.839 | 76 | retained |
| match_127 | 1 | 32.555 | 851 | zerg | 7->8 | 14->16 | 75.865 | 80 | retained |
| match_128 | 1 | 19.76 | 545 | zerg | 6->7 | 12->14 | 74.514 | 79 | retained |
| match_129 | 1 | 22.395 | 599 | zerg | 6->7 | 12->14 | 65.775 | 70 | retained |
| match_130 | 1 | 38.288 | 989 | protoss | 7->8 | 14->16 | 77.363 | 81 | retained |
| match_131 | 1 | 19.96 | 549 | zerg | 6->7 | 12->14 | 73.752 | 78 | retained |
| match_132 | 1 | 23.125 | 629 | zerg | 6->7 | 12->14 | 78.394 | 82 | retained |
| match_133 | 1 | 38.875 | 997 | protoss | 7->8 | 14->16 | 71.386 | 75 | retained |
| match_134 | 1 | 20.292 | 587 | zerg | 6->7 | 12->14 | 103.847 | 108 | retained |
| match_135 | 1 | 20.48 | 555 | zerg | 6->7 | 12->14 | 67.371 | 71 | retained |
| match_136 | 1 | 23.655 | 641 | protoss | 6->7 | 12->14 | 77.774 | 82 | retained |
| match_137 | 1 | 36.6 | 945 | protoss | 7->8 | 14->16 | 73.554 | 78 | retained |
| match_138 | 1 | 30.36 | 795 | protoss | 6->7 | 12->14 | 72.128 | 76 | retained |
| match_139 | 1 | 12.24 | 373 | zerg | 5->6 | 10->12 | 81.566 | 86 | retained |
| match_140 | 1 | 38.557 | 987 | terran | 7->8 | 14->16 | 68.958 | 73 | retained |
| match_141 | 1 | 33 | 863 | zerg | 7->8 | 14->16 | 77.27 | 81 | retained |
| match_142 | 1 | 30.921 | 795 | zerg | 7->8 | 14->16 | 58.771 | 63 | retained |
| match_143 | 1 | 22.33 | 569 | zerg | 6->7 | 12->14 | 37.323 | 41 | retained |
| match_144 | 1 | 20.68 | 571 | zerg | 6->7 | 12->14 | 78.609 | 83 | retained |
| match_145 | 1 | 32.191 | 819 | zerg | 7->8 | 14->16 | 52.532 | 57 | retained |
| match_146 | 1 | 31.383 | 823 | zerg | 7->8 | 14->16 | 75.771 | 80 | retained |
| match_147 | 1 | 20.92 | 569 | zerg | 6->7 | 12->14 | 70.895 | 75 | retained |
| match_148 | 1 | 38.56 | 995 | terran | 7->8 | 14->16 | 76.886 | 81 | retained |
| match_149 | 1 | 31.24 | 827 | zerg | 7->8 | 14->16 | 83.176 | 87 | retained |
| match_150 | 1 | 38.2 | 995 | terran | 7->8 | 14->16 | 85.458 | 89 | retained |
| match_151 | 1 | 23.163 | 573 | zerg | 6->7 | 12->14 | 21.489 | 25 | retained |
| match_152 | 1 | 31.52 | 831 | zerg | 7->8 | 14->16 | 80.509 | 85 | retained |
| match_153 | 1 | 31.687 | 849 | zerg | 7->8 | 14->16 | 94.533 | 99 | retained |
| match_154 | 1 | 25.664 | 679 | protoss | 6->7 | 12->14 | 67.94 | 72 | retained |
| match_155 | 1 | 20.627 | 575 | zerg | 6->7 | 12->14 | 83.871 | 88 | retained |
| match_156 | 1 | 40.214 | 1031 | protoss | 7->8 | 14->16 | 73.505 | 78 | retained |
| match_157 | 1 | 26.16 | 701 | terran | 6->7 | 12->14 | 78.13 | 82 | retained |
| match_158 | 1 | 26.118 | 689 | terran | 6->7 | 12->14 | 67.13 | 71 | retained |
| match_159 | 1 | 22.826 | 611 | zerg | 6->7 | 12->14 | 67.513 | 72 | retained |
| match_160 | 1 | 22.624 | 611 | zerg | 6->7 | 12->14 | 72.323 | 76 | retained |
| match_161 | 1 | 21.06 | 577 | zerg | 6->7 | 12->14 | 75.561 | 80 | retained |
| match_162 | 1 | 21.093 | 579 | zerg | 6->7 | 12->14 | 76.776 | 81 | retained |
| match_163 | 1 | 21.758 | 603 | zerg | 6->7 | 12->14 | 84.942 | 89 | retained |
| match_164 | 1 | 30.96 | 809 | zerg | 7->8 | 14->16 | 71.842 | 76 | retained |
| match_165 | 1 | 21.52 | 583 | zerg | 6->7 | 12->14 | 70.609 | 75 | retained |
| match_166 | 1 | 33.04 | 853 | zerg | 7->8 | 14->16 | 66.318 | 70 | retained |
| match_167 | 1 | 28.933 | 817 | zerg | 7->8 | 14->16 | 128.105 | 132 | retained |
| match_168 | 1 | 24.4 | 675 | terran | 6->7 | 12->14 | 94.036 | 98 | retained |
| match_169 | 1 | 25.3 | 675 | terran | 6->7 | 12->14 | 72.607 | 77 | retained |
| match_170 | 1 | 25.367 | 679 | protoss | 6->7 | 12->14 | 75.012 | 79 | retained |
| match_171 | 1 | 23.533 | 613 | zerg | 6->7 | 12->14 | 52.679 | 57 | retained |
| match_172 | 1 | 26.667 | 707 | terran | 6->7 | 12->14 | 72.059 | 76 | retained |
| match_173 | 1 | 21.833 | 583 | zerg | 6->7 | 12->14 | 63.156 | 67 | retained |
| match_174 | 1 | 22.233 | 571 | zerg | 6->7 | 12->14 | 41.632 | 46 | retained |
| match_175 | 1 | 24.967 | 675 | protoss | 6->7 | 12->14 | 80.536 | 85 | retained |
| match_176 | 1 | 22.867 | 619 | zerg | 6->7 | 12->14 | 74.537 | 79 | retained |
| match_177 | 1 | 37.333 | 963 | protoss | 7->8 | 14->16 | 74.101 | 78 | retained |
| match_178 | 1 | 12.8 | 375 | zerg | 5->6 | 10->12 | 70.232 | 74 | retained |
| match_179 | 1 | 34.567 | 889 | zerg | 7->8 | 14->16 | 65.96 | 70 | retained |
| match_180 | 1 | 20.567 | 561 | zerg | 6->7 | 12->14 | 71.3 | 75 | retained |
| match_181 | 1 | 22.367 | 601 | zerg | 6->7 | 12->14 | 68.442 | 72 | retained |
| match_182 | 1 | 21 | 577 | zerg | 6->7 | 12->14 | 76.99 | 81 | retained |
| match_183 | 1 | 26.3 | 679 | protoss | 6->7 | 12->14 | 52.797 | 57 | retained |
| match_184 | 1 | 14.567 | 409 | protoss | 5->6 | 10->12 | 62.16 | 66 | retained |
| match_185 | 1 | 20.533 | 559 | zerg | 6->7 | 12->14 | 70.109 | 74 | retained |
| match_186 | 1 | 11.933 | 363 | zerg | 5->6 | 10->12 | 78.875 | 83 | retained |
| match_187 | 1 | 13.567 | 403 | zerg | 5->6 | 10->12 | 79.97 | 84 | retained |
| match_188 | 1 | 14.833 | 425 | zerg | 5->6 | 10->12 | 71.826 | 76 | retained |
| match_189 | 1 | 26.867 | 719 | terran | 6->7 | 12->14 | 79.297 | 83 | retained |
| match_190 | 1 | 19.8 | 549 | zerg | 6->7 | 12->14 | 77.562 | 82 | retained |
| match_191 | 1 | 32.333 | 847 | zerg | 7->8 | 14->16 | 77.151 | 81 | retained |
| match_192 | 1 | 31.967 | 807 | zerg | 7->8 | 14->16 | 45.866 | 50 | retained |
| match_193 | 1 | 33.333 | 837 | zerg | 7->8 | 14->16 | 43.341 | 47 | retained |
| match_194 | 1 | 33.9 | 849 | zerg | 7->8 | 14->16 | 41.841 | 46 | retained |
| match_195 | 1 | 35.967 | 925 | zerg | 7->8 | 14->16 | 68.626 | 73 | retained |
| match_196 | 1 | 42.633 | 1027 | protoss | 7->8 | 14->16 | 11.908 | 16 | retained |
| match_197 | 1 | 39.1 | 1003 | protoss | 7->8 | 14->16 | 72.029 | 76 | retained |
| match_198 | 1 | 31.4 | 803 | zerg | 7->8 | 14->16 | 55.366 | 59 | retained |
| match_199 | 1 | 40.067 | 954 | zerg | 7->8 | 14->16 | 0.005 | 4 | retained |
| match_200 | 1 | 38.433 | 977 | protoss | 7->8 | 14->16 | 61.91 | 66 | retained |
| match_201 | 1 | 42.5 | 1047 | protoss | 7->8 | 14->16 | 35.075 | 39 | retained |
| match_202 | 1 | 38.667 | 991 | terran | 7->8 | 14->16 | 70.339 | 74 | retained |
| match_203 | 1 | 31.4 | 823 | zerg | 7->8 | 14->16 | 75.366 | 79 | retained |
| match_204 | 1 | 39.133 | 1009 | terran | 7->8 | 14->16 | 77.243 | 81 | retained |
| match_205 | 1 | 34.3 | 885 | zerg | 7->8 | 14->16 | 68.317 | 72 | retained |
| match_206 | 1 | 38.267 | 977 | protoss | 7->8 | 14->16 | 65.863 | 70 | retained |
| match_207 | 1 | 35.167 | 907 | zerg | 7->8 | 14->16 | 69.674 | 74 | retained |
| match_208 | 1 | 31.5 | 821 | zerg | 7->8 | 14->16 | 70.985 | 75 | retained |
| match_209 | 1 | 25.133 | 679 | terran | 6->7 | 12->14 | 80.583 | 85 | retained |
| match_210 | 1 | 24.333 | 653 | zerg | 6->7 | 12->14 | 73.631 | 78 | retained |
| match_211 | 1 | 38.1 | 975 | terran | 7->8 | 14->16 | 67.839 | 72 | retained |
| match_212 | 1 | 25.2 | 671 | terran | 6->7 | 12->14 | 70.988 | 75 | retained |
| match_213 | 1 | 38.433 | 975 | protoss | 7->8 | 14->16 | 59.91 | 64 | retained |
| match_214 | 1 | 39 | 993 | terran | 7->8 | 14->16 | 64.41 | 68 | retained |
| match_215 | 1 | 39.367 | 1003 | protoss | 7->8 | 14->16 | 65.672 | 70 | retained |
| match_216 | 1 | 37.867 | 983 | protoss | 7->8 | 14->16 | 81.387 | 85 | retained |
| match_217 | 1 | 21.667 | 579 | zerg | 6->7 | 12->14 | 63.109 | 67 | retained |
| match_218 | 1 | 41.467 | 1047 | protoss | 7->8 | 14->16 | 59.671 | 64 | retained |
| match_219 | 1 | 32.967 | 845 | zerg | 7->8 | 14->16 | 60.056 | 64 | retained |
| match_220 | 1 | 21.1 | 565 | zerg | 6->7 | 12->14 | 62.609 | 67 | retained |
| match_221 | 1 | 32.467 | 845 | zerg | 7->8 | 14->16 | 71.961 | 76 | retained |
| match_222 | 1 | 21.2 | 555 | zerg | 6->7 | 12->14 | 50.228 | 54 | retained |
| match_223 | 1 | 32.5 | 851 | zerg | 7->8 | 14->16 | 77.175 | 81 | retained |
| match_224 | 1 | 21.933 | 599 | zerg | 6->7 | 12->14 | 76.775 | 81 | retained |
| match_225 | 1 | 39.667 | 1011 | protoss | 7->8 | 14->16 | 66.529 | 71 | retained |
| match_226 | 1 | 39.9 | 1021 | protoss | 7->8 | 14->16 | 70.981 | 75 | retained |
| match_227 | 1 | 21.3 | 583 | zerg | 6->7 | 12->14 | 75.847 | 80 | retained |
| match_228 | 1 | 20.833 | 573 | zerg | 6->7 | 12->14 | 76.966 | 81 | retained |
| match_229 | 1 | 12.933 | 385 | zerg | 5->6 | 10->12 | 77.065 | 81 | retained |
| match_230 | 1 | 32.367 | 843 | zerg | 7->8 | 14->16 | 72.342 | 76 | retained |
| match_231 | 1 | 21.8 | 573 | zerg | 6->7 | 12->14 | 53.942 | 58 | retained |
| match_232 | 1 | 21 | 553 | zerg | 6->7 | 12->14 | 52.99 | 57 | retained |
| match_233 | 1 | 31.167 | 823 | zerg | 7->8 | 14->16 | 80.914 | 85 | retained |
| match_234 | 1 | 25.767 | 691 | terran | 6->7 | 12->14 | 77.488 | 81 | retained |
| match_235 | 1 | 31.333 | 821 | zerg | 7->8 | 14->16 | 74.961 | 79 | retained |
| match_236 | 1 | 31.567 | 819 | zerg | 7->8 | 14->16 | 67.39 | 71 | retained |
| match_237 | 1 | 42.667 | 1091 | protoss | 7->8 | 14->16 | 75.099 | 79 | retained |
| match_238 | 1 | 31.467 | 819 | zerg | 7->8 | 14->16 | 69.771 | 74 | retained |
| match_239 | 1 | 33.267 | 849 | zerg | 7->8 | 14->16 | 56.913 | 61 | retained |

## Excluded Matches

| Match | Present in synchronized dataset | Status |
|---|---|---|
| match_240 | False | excluded_from_current_dataset |
| match_241 | False | excluded_from_current_dataset |