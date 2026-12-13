import math
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


RAW_LOG = r'''
{'loss': '0.6423', 'grad_norm': '2.578', 'learning_rate': '4.988e-05', 'epoch': '0.009363'}                                                                                                             
{'loss': '0.6344', 'grad_norm': '2.299', 'learning_rate': '4.972e-05', 'epoch': '0.01873'}                                                                                                              
{'loss': '0.5444', 'grad_norm': '2.236', 'learning_rate': '4.956e-05', 'epoch': '0.02809'}                                                                                                              
{'loss': '0.535', 'grad_norm': '2.644', 'learning_rate': '4.941e-05', 'epoch': '0.03745'}                                                                                                               
{'loss': '0.5721', 'grad_norm': '2.427', 'learning_rate': '4.925e-05', 'epoch': '0.04682'}                                                                                                              
{'loss': '0.5888', 'grad_norm': '2.366', 'learning_rate': '4.909e-05', 'epoch': '0.05618'}                                                                                                              
{'loss': '0.5132', 'grad_norm': '2.077', 'learning_rate': '4.894e-05', 'epoch': '0.06554'}                                                                                                              
{'loss': '0.5228', 'grad_norm': '2.722', 'learning_rate': '4.878e-05', 'epoch': '0.07491'}                                                                                                              
{'loss': '0.5188', 'grad_norm': '1.98', 'learning_rate': '4.863e-05', 'epoch': '0.08427'}                                                                                                               
{'loss': '0.5449', 'grad_norm': '1.99', 'learning_rate': '4.847e-05', 'epoch': '0.09363'}                                                                                                               
{'loss': '0.43', 'grad_norm': '2.268', 'learning_rate': '4.831e-05', 'epoch': '0.103'}                                                                                                                  
{'loss': '0.4302', 'grad_norm': '2.981', 'learning_rate': '4.816e-05', 'epoch': '0.1124'}                                                                                                               
{'loss': '0.4713', 'grad_norm': '2.211', 'learning_rate': '4.8e-05', 'epoch': '0.1217'}                                                                                                                 
{'loss': '0.4379', 'grad_norm': '2.63', 'learning_rate': '4.785e-05', 'epoch': '0.1311'}                                                                                                                
{'loss': '0.3943', 'grad_norm': '2.56', 'learning_rate': '4.769e-05', 'epoch': '0.1404'}                                                                                                                
{'loss': '0.4293', 'grad_norm': '2.457', 'learning_rate': '4.753e-05', 'epoch': '0.1498'}                                                                                                               
{'loss': '0.4281', 'grad_norm': '3.317', 'learning_rate': '4.738e-05', 'epoch': '0.1592'}                                                                                                               
{'loss': '0.4533', 'grad_norm': '2.374', 'learning_rate': '4.722e-05', 'epoch': '0.1685'}                                                                                                               
{'loss': '0.3356', 'grad_norm': '2.603', 'learning_rate': '4.707e-05', 'epoch': '0.1779'}                                                                                                               
{'loss': '0.3925', 'grad_norm': '2.838', 'learning_rate': '4.691e-05', 'epoch': '0.1873'}
{'loss': '0.3646', 'grad_norm': '2.615', 'learning_rate': '4.675e-05', 'epoch': '0.1966'}                                                                                                               
{'loss': '0.3727', 'grad_norm': '3.263', 'learning_rate': '4.66e-05', 'epoch': '0.206'}                                                                                                                 
{'loss': '0.3891', 'grad_norm': '3.055', 'learning_rate': '4.644e-05', 'epoch': '0.2154'}                                                                                                               
{'loss': '0.2836', 'grad_norm': '2.765', 'learning_rate': '4.629e-05', 'epoch': '0.2247'}                                                                                                               
{'loss': '0.3174', 'grad_norm': '4.111', 'learning_rate': '4.613e-05', 'epoch': '0.2341'}                                                                                                               
{'loss': '0.3847', 'grad_norm': '6.354', 'learning_rate': '4.597e-05', 'epoch': '0.2434'}                                                                                                               
{'loss': '0.3846', 'grad_norm': '2.925', 'learning_rate': '4.582e-05', 'epoch': '0.2528'}                                                                                                               
{'loss': '0.3561', 'grad_norm': '3.599', 'learning_rate': '4.566e-05', 'epoch': '0.2622'}                                                                                                               
{'loss': '0.3632', 'grad_norm': '3.671', 'learning_rate': '4.551e-05', 'epoch': '0.2715'}                                                                                                               
{'loss': '0.3577', 'grad_norm': '2.962', 'learning_rate': '4.535e-05', 'epoch': '0.2809'}                                                                                                               
{'loss': '0.3443', 'grad_norm': '3.969', 'learning_rate': '4.519e-05', 'epoch': '0.2903'}                                                                                                               
{'loss': '0.2641', 'grad_norm': '4.201', 'learning_rate': '4.504e-05', 'epoch': '0.2996'}                                                                                                               
{'loss': '0.3648', 'grad_norm': '3.965', 'learning_rate': '4.488e-05', 'epoch': '0.309'}                                                                                                                
{'loss': '0.2695', 'grad_norm': '4.551', 'learning_rate': '4.473e-05', 'epoch': '0.3184'}                                                                                                               
{'loss': '0.2839', 'grad_norm': '3.182', 'learning_rate': '4.457e-05', 'epoch': '0.3277'}                                                                                                               
{'loss': '0.352', 'grad_norm': '3.225', 'learning_rate': '4.441e-05', 'epoch': '0.3371'}                                                                                                                
{'loss': '0.2706', 'grad_norm': '3.948', 'learning_rate': '4.426e-05', 'epoch': '0.3464'}                                                                                                               
{'loss': '0.3129', 'grad_norm': '4.607', 'learning_rate': '4.41e-05', 'epoch': '0.3558'}                                                                                                                
{'loss': '0.2621', 'grad_norm': '3.489', 'learning_rate': '4.395e-05', 'epoch': '0.3652'}                                                                                                               
{'loss': '0.2376', 'grad_norm': '4.641', 'learning_rate': '4.379e-05', 'epoch': '0.3745'}
{'loss': '0.2707', 'grad_norm': '5.313', 'learning_rate': '4.363e-05', 'epoch': '0.3839'}                                                                                                               
{'loss': '0.2949', 'grad_norm': '4.098', 'learning_rate': '4.348e-05', 'epoch': '0.3933'}                                                                                                               
{'loss': '0.396', 'grad_norm': '3.096', 'learning_rate': '4.332e-05', 'epoch': '0.4026'}                                                                                                                
{'loss': '0.2602', 'grad_norm': '4.082', 'learning_rate': '4.316e-05', 'epoch': '0.412'}                                                                                                                
{'loss': '0.295', 'grad_norm': '3.613', 'learning_rate': '4.301e-05', 'epoch': '0.4213'}                                                                                                                
{'loss': '0.2512', 'grad_norm': '3.933', 'learning_rate': '4.285e-05', 'epoch': '0.4307'}                                                                                                               
{'loss': '0.2472', 'grad_norm': '3.406', 'learning_rate': '4.27e-05', 'epoch': '0.4401'}                                                                                                                
{'loss': '0.2806', 'grad_norm': '3.923', 'learning_rate': '4.254e-05', 'epoch': '0.4494'}                                                                                                               
{'loss': '0.2471', 'grad_norm': '4.144', 'learning_rate': '4.238e-05', 'epoch': '0.4588'}                                                                                                               
{'loss': '0.2839', 'grad_norm': '4.321', 'learning_rate': '4.223e-05', 'epoch': '0.4682'}                                                                                                               
{'loss': '0.242', 'grad_norm': '4.282', 'learning_rate': '4.207e-05', 'epoch': '0.4775'}                                                                                                                
{'loss': '0.3352', 'grad_norm': '4.691', 'learning_rate': '4.192e-05', 'epoch': '0.4869'}                                                                                                               
{'loss': '0.2726', 'grad_norm': '4.645', 'learning_rate': '4.176e-05', 'epoch': '0.4963'}                                                                                                               
{'loss': '0.2607', 'grad_norm': '4.677', 'learning_rate': '4.16e-05', 'epoch': '0.5056'}                                                                                                                
{'loss': '0.2893', 'grad_norm': '3.705', 'learning_rate': '4.145e-05', 'epoch': '0.515'}                                                                                                                
{'loss': '0.3171', 'grad_norm': '4.34', 'learning_rate': '4.129e-05', 'epoch': '0.5243'}                                                                                                                
{'loss': '0.3448', 'grad_norm': '4.577', 'learning_rate': '4.114e-05', 'epoch': '0.5337'}                                                                                                               
{'loss': '0.2214', 'grad_norm': '5.218', 'learning_rate': '4.098e-05', 'epoch': '0.5431'}                                                                                                               
{'loss': '0.3022', 'grad_norm': '4.977', 'learning_rate': '4.082e-05', 'epoch': '0.5524'}                                                                                                               
{'loss': '0.2629', 'grad_norm': '4.743', 'learning_rate': '4.067e-05', 'epoch': '0.5618'}
{'loss': '0.3252', 'grad_norm': '4.131', 'learning_rate': '4.051e-05', 'epoch': '0.5712'}                                                                                                               
{'loss': '0.2652', 'grad_norm': '6.43', 'learning_rate': '4.036e-05', 'epoch': '0.5805'}                                                                                                                
{'loss': '0.2782', 'grad_norm': '5.746', 'learning_rate': '4.02e-05', 'epoch': '0.5899'}                                                                                                                
{'loss': '0.2387', 'grad_norm': '3.521', 'learning_rate': '4.004e-05', 'epoch': '0.5993'}                                                                                                               
{'loss': '0.1992', 'grad_norm': '3.783', 'learning_rate': '3.989e-05', 'epoch': '0.6086'}                                                                                                               
{'loss': '0.3215', 'grad_norm': '4.241', 'learning_rate': '3.973e-05', 'epoch': '0.618'}                                                                                                                
{'loss': '0.2778', 'grad_norm': '3.743', 'learning_rate': '3.958e-05', 'epoch': '0.6273'}                                                                                                               
{'loss': '0.2629', 'grad_norm': '4.529', 'learning_rate': '3.942e-05', 'epoch': '0.6367'}                                                                                                               
{'loss': '0.2376', 'grad_norm': '3.382', 'learning_rate': '3.926e-05', 'epoch': '0.6461'}                                                                                                               
{'loss': '0.2898', 'grad_norm': '4.467', 'learning_rate': '3.911e-05', 'epoch': '0.6554'}                                                                                                               
{'loss': '0.2281', 'grad_norm': '4.847', 'learning_rate': '3.895e-05', 'epoch': '0.6648'}                                                                                                               
{'loss': '0.248', 'grad_norm': '5.38', 'learning_rate': '3.88e-05', 'epoch': '0.6742'}                                                                                                                  
{'loss': '0.2583', 'grad_norm': '4.077', 'learning_rate': '3.864e-05', 'epoch': '0.6835'}                                                                                                               
{'loss': '0.3941', 'grad_norm': '3.243', 'learning_rate': '3.848e-05', 'epoch': '0.6929'}                                                                                                               
{'loss': '0.2604', 'grad_norm': '5.07', 'learning_rate': '3.833e-05', 'epoch': '0.7022'}                                                                                                                
{'loss': '0.2624', 'grad_norm': '4.643', 'learning_rate': '3.817e-05', 'epoch': '0.7116'}                                                                                                               
{'loss': '0.2889', 'grad_norm': '4.561', 'learning_rate': '3.801e-05', 'epoch': '0.721'}                                                                                                                
{'loss': '0.2665', 'grad_norm': '4.123', 'learning_rate': '3.786e-05', 'epoch': '0.7303'}                                                                                                               
{'loss': '0.1982', 'grad_norm': '4.56', 'learning_rate': '3.77e-05', 'epoch': '0.7397'}                                                                                                                 
{'loss': '0.3269', 'grad_norm': '4.44', 'learning_rate': '3.755e-05', 'epoch': '0.7491'}
{'loss': '0.3328', 'grad_norm': '5.688', 'learning_rate': '3.739e-05', 'epoch': '0.7584'}                                                                                                               
{'loss': '0.2361', 'grad_norm': '4.006', 'learning_rate': '3.723e-05', 'epoch': '0.7678'}                                                                                                               
{'loss': '0.2403', 'grad_norm': '4.524', 'learning_rate': '3.708e-05', 'epoch': '0.7772'}                                                                                                               
{'loss': '0.2307', 'grad_norm': '4.002', 'learning_rate': '3.692e-05', 'epoch': '0.7865'}                                                                                                               
{'loss': '0.2273', 'grad_norm': '4.797', 'learning_rate': '3.677e-05', 'epoch': '0.7959'}                                                                                                               
{'loss': '0.2615', 'grad_norm': '4.244', 'learning_rate': '3.661e-05', 'epoch': '0.8052'}                                                                                                               
{'loss': '0.2598', 'grad_norm': '3.508', 'learning_rate': '3.645e-05', 'epoch': '0.8146'}                                                                                                               
{'loss': '0.2273', 'grad_norm': '4.596', 'learning_rate': '3.63e-05', 'epoch': '0.824'}                                                                                                                 
{'loss': '0.2583', 'grad_norm': '5.188', 'learning_rate': '3.614e-05', 'epoch': '0.8333'}                                                                                                               
{'loss': '0.2701', 'grad_norm': '4.703', 'learning_rate': '3.599e-05', 'epoch': '0.8427'}                                                                                                               
{'loss': '0.2528', 'grad_norm': '3.119', 'learning_rate': '3.583e-05', 'epoch': '0.8521'}                                                                                                               
{'loss': '0.2072', 'grad_norm': '4.501', 'learning_rate': '3.567e-05', 'epoch': '0.8614'}                                                                                                               
{'loss': '0.2293', 'grad_norm': '4.728', 'learning_rate': '3.552e-05', 'epoch': '0.8708'}                                                                                                               
{'loss': '0.2325', 'grad_norm': '5.124', 'learning_rate': '3.536e-05', 'epoch': '0.8801'}                                                                                                               
{'loss': '0.2763', 'grad_norm': '5.629', 'learning_rate': '3.521e-05', 'epoch': '0.8895'}                                                                                                               
{'loss': '0.252', 'grad_norm': '5.084', 'learning_rate': '3.505e-05', 'epoch': '0.8989'}                                                                                                                
{'loss': '0.2457', 'grad_norm': '5.368', 'learning_rate': '3.489e-05', 'epoch': '0.9082'}                                                                                                               
{'loss': '0.3043', 'grad_norm': '4.699', 'learning_rate': '3.474e-05', 'epoch': '0.9176'}                                                                                                               
{'loss': '0.2678', 'grad_norm': '5.01', 'learning_rate': '3.458e-05', 'epoch': '0.927'}                                                                                                                 
{'loss': '0.2206', 'grad_norm': '4.497', 'learning_rate': '3.443e-05', 'epoch': '0.9363'}
{'loss': '0.2452', 'grad_norm': '5.248', 'learning_rate': '3.427e-05', 'epoch': '0.9457'}                                                                                                               
{'loss': '0.2519', 'grad_norm': '3.378', 'learning_rate': '3.411e-05', 'epoch': '0.9551'}                                                                                                               
{'loss': '0.2084', 'grad_norm': '3.414', 'learning_rate': '3.396e-05', 'epoch': '0.9644'}                                                                                                               
{'loss': '0.2835', 'grad_norm': '9.104', 'learning_rate': '3.38e-05', 'epoch': '0.9738'}                                                                                                                
{'loss': '0.2656', 'grad_norm': '3.406', 'learning_rate': '3.365e-05', 'epoch': '0.9831'}                                                                                                               
{'loss': '0.2318', 'grad_norm': '5.26', 'learning_rate': '3.349e-05', 'epoch': '0.9925'}                                                                                                                
{'loss': '0.2277', 'grad_norm': '6.398', 'learning_rate': '3.333e-05', 'epoch': '1.002'}                                                                                                                
{'loss': '0.2408', 'grad_norm': '4.893', 'learning_rate': '3.318e-05', 'epoch': '1.011'}                                                                                                                
{'loss': '0.2246', 'grad_norm': '6.075', 'learning_rate': '3.302e-05', 'epoch': '1.021'}                                                                                                                
{'loss': '0.1941', 'grad_norm': '5.831', 'learning_rate': '3.287e-05', 'epoch': '1.03'}                                                                                                                 
{'loss': '0.2713', 'grad_norm': '4.733', 'learning_rate': '3.271e-05', 'epoch': '1.039'}                                                                                                                
{'loss': '0.2301', 'grad_norm': '4.144', 'learning_rate': '3.255e-05', 'epoch': '1.049'}                                                                                                                
{'loss': '0.2276', 'grad_norm': '4.036', 'learning_rate': '3.24e-05', 'epoch': '1.058'}                                                                                                                 
{'loss': '0.2705', 'grad_norm': '4.845', 'learning_rate': '3.224e-05', 'epoch': '1.067'}                                                                                                                
{'loss': '0.2189', 'grad_norm': '4.407', 'learning_rate': '3.208e-05', 'epoch': '1.077'}                                                                                                                
{'loss': '0.2039', 'grad_norm': '4.676', 'learning_rate': '3.193e-05', 'epoch': '1.086'}                                                                                                                
{'loss': '0.2211', 'grad_norm': '4.61', 'learning_rate': '3.177e-05', 'epoch': '1.096'}                                                                                                                 
{'loss': '0.1791', 'grad_norm': '4.755', 'learning_rate': '3.162e-05', 'epoch': '1.105'}                                                                                                                
{'loss': '0.2411', 'grad_norm': '5.551', 'learning_rate': '3.146e-05', 'epoch': '1.114'}                                                                                                                
{'loss': '0.179', 'grad_norm': '4.397', 'learning_rate': '3.13e-05', 'epoch': '1.124'} 
{'loss': '0.1988', 'grad_norm': '5.649', 'learning_rate': '3.115e-05', 'epoch': '1.133'}                                                                                                                
{'loss': '0.1819', 'grad_norm': '4.351', 'learning_rate': '3.099e-05', 'epoch': '1.142'}                                                                                                                
{'loss': '0.196', 'grad_norm': '3.74', 'learning_rate': '3.084e-05', 'epoch': '1.152'}                                                                                                                  
{'loss': '0.1909', 'grad_norm': '3.978', 'learning_rate': '3.068e-05', 'epoch': '1.161'}                                                                                                                
{'loss': '0.1936', 'grad_norm': '7.405', 'learning_rate': '3.052e-05', 'epoch': '1.17'}                                                                                                                 
{'loss': '0.2135', 'grad_norm': '5.925', 'learning_rate': '3.037e-05', 'epoch': '1.18'}                                                                                                                 
{'loss': '0.2351', 'grad_norm': '4.965', 'learning_rate': '3.021e-05', 'epoch': '1.189'}                                                                                                                
{'loss': '0.2225', 'grad_norm': '4.053', 'learning_rate': '3.006e-05', 'epoch': '1.199'}                                                                                                                
{'loss': '0.276', 'grad_norm': '5.606', 'learning_rate': '2.99e-05', 'epoch': '1.208'}                                                                                                                  
{'loss': '0.2516', 'grad_norm': '4.582', 'learning_rate': '2.974e-05', 'epoch': '1.217'}                                                                                                                
{'loss': '0.2215', 'grad_norm': '3.796', 'learning_rate': '2.959e-05', 'epoch': '1.227'}                                                                                                                
{'loss': '0.2256', 'grad_norm': '4.933', 'learning_rate': '2.943e-05', 'epoch': '1.236'}                                                                                                                
{'loss': '0.2215', 'grad_norm': '4.406', 'learning_rate': '2.928e-05', 'epoch': '1.245'}                                                                                                                
{'loss': '0.2864', 'grad_norm': '5.707', 'learning_rate': '2.912e-05', 'epoch': '1.255'}                                                                                                                
{'loss': '0.2182', 'grad_norm': '5.282', 'learning_rate': '2.896e-05', 'epoch': '1.264'}                                                                                                                
{'loss': '0.1979', 'grad_norm': '3.676', 'learning_rate': '2.881e-05', 'epoch': '1.273'}                                                                                                                
{'loss': '0.2278', 'grad_norm': '4.051', 'learning_rate': '2.865e-05', 'epoch': '1.283'}                                                                                                                
{'loss': '0.2561', 'grad_norm': '5.381', 'learning_rate': '2.85e-05', 'epoch': '1.292'}                                                                                                                 
{'loss': '0.2727', 'grad_norm': '4.683', 'learning_rate': '2.834e-05', 'epoch': '1.301'}                                                                                                                
{'loss': '0.2336', 'grad_norm': '7.372', 'learning_rate': '2.818e-05', 'epoch': '1.311'}
{'loss': '0.2678', 'grad_norm': '5.397', 'learning_rate': '2.803e-05', 'epoch': '1.32'}                                                                                                                 
{'loss': '0.2414', 'grad_norm': '5.652', 'learning_rate': '2.787e-05', 'epoch': '1.33'}                                                                                                                 
{'loss': '0.2147', 'grad_norm': '5.592', 'learning_rate': '2.772e-05', 'epoch': '1.339'}                                                                                                                
{'loss': '0.2112', 'grad_norm': '3.414', 'learning_rate': '2.756e-05', 'epoch': '1.348'}                                                                                                                
{'loss': '0.2341', 'grad_norm': '5.375', 'learning_rate': '2.74e-05', 'epoch': '1.358'}                                                                                                                 
{'loss': '0.2278', 'grad_norm': '5.786', 'learning_rate': '2.725e-05', 'epoch': '1.367'}                                                                                                                
{'loss': '0.266', 'grad_norm': '4.638', 'learning_rate': '2.709e-05', 'epoch': '1.376'}                                                                                                                 
{'loss': '0.2311', 'grad_norm': '4.642', 'learning_rate': '2.694e-05', 'epoch': '1.386'}                                                                                                                
{'loss': '0.2115', 'grad_norm': '4.24', 'learning_rate': '2.678e-05', 'epoch': '1.395'}                                                                                                                 
{'loss': '0.227', 'grad_norm': '5.09', 'learning_rate': '2.662e-05', 'epoch': '1.404'}                                                                                                                  
{'loss': '0.2575', 'grad_norm': '5.143', 'learning_rate': '2.647e-05', 'epoch': '1.414'}                                                                                                                
{'loss': '0.2375', 'grad_norm': '4.883', 'learning_rate': '2.631e-05', 'epoch': '1.423'}                                                                                                                
{'loss': '0.1961', 'grad_norm': '5.2', 'learning_rate': '2.615e-05', 'epoch': '1.433'}                                                                                                                  
{'loss': '0.2296', 'grad_norm': '4.286', 'learning_rate': '2.6e-05', 'epoch': '1.442'}                                                                                                                  
{'loss': '0.1626', 'grad_norm': '4.56', 'learning_rate': '2.584e-05', 'epoch': '1.451'}                                                                                                                 
{'loss': '0.2134', 'grad_norm': '4.933', 'learning_rate': '2.569e-05', 'epoch': '1.461'}                                                                                                                
{'loss': '0.1742', 'grad_norm': '4.176', 'learning_rate': '2.553e-05', 'epoch': '1.47'}                                                                                                                 
{'loss': '0.2176', 'grad_norm': '5.928', 'learning_rate': '2.537e-05', 'epoch': '1.479'}                                                                                                                
{'loss': '0.2667', 'grad_norm': '5.974', 'learning_rate': '2.522e-05', 'epoch': '1.489'}                                                                                                                
{'loss': '0.2696', 'grad_norm': '5.496', 'learning_rate': '2.506e-05', 'epoch': '1.498'}
{'loss': '0.2133', 'grad_norm': '4.456', 'learning_rate': '2.491e-05', 'epoch': '1.507'}                                                                                                                
{'loss': '0.2588', 'grad_norm': '3.289', 'learning_rate': '2.475e-05', 'epoch': '1.517'}                                                                                                                
{'loss': '0.2078', 'grad_norm': '4.807', 'learning_rate': '2.459e-05', 'epoch': '1.526'}                                                                                                                
{'loss': '0.2227', 'grad_norm': '5.645', 'learning_rate': '2.444e-05', 'epoch': '1.536'}                                                                                                                
{'loss': '0.1957', 'grad_norm': '4.009', 'learning_rate': '2.428e-05', 'epoch': '1.545'}                                                                                                                
{'loss': '0.2235', 'grad_norm': '4.245', 'learning_rate': '2.413e-05', 'epoch': '1.554'}                                                                                                                
{'loss': '0.2691', 'grad_norm': '4.633', 'learning_rate': '2.397e-05', 'epoch': '1.564'}                                                                                                                
{'loss': '0.2038', 'grad_norm': '6.255', 'learning_rate': '2.381e-05', 'epoch': '1.573'}                                                                                                                
{'loss': '0.2275', 'grad_norm': '4.897', 'learning_rate': '2.366e-05', 'epoch': '1.582'}                                                                                                                
{'loss': '0.2093', 'grad_norm': '4.332', 'learning_rate': '2.35e-05', 'epoch': '1.592'}                                                                                                                 
{'loss': '0.2178', 'grad_norm': '5.704', 'learning_rate': '2.335e-05', 'epoch': '1.601'}                                                                                                                
{'loss': '0.2112', 'grad_norm': '4.488', 'learning_rate': '2.319e-05', 'epoch': '1.61'}                                                                                                                 
{'loss': '0.1963', 'grad_norm': '5.771', 'learning_rate': '2.303e-05', 'epoch': '1.62'}                                                                                                                 
{'loss': '0.205', 'grad_norm': '4.151', 'learning_rate': '2.288e-05', 'epoch': '1.629'}                                                                                                                 
{'loss': '0.2126', 'grad_norm': '4.82', 'learning_rate': '2.272e-05', 'epoch': '1.639'}                                                                                                                 
{'loss': '0.2782', 'grad_norm': '6.23', 'learning_rate': '2.257e-05', 'epoch': '1.648'}                                                                                                                 
{'loss': '0.236', 'grad_norm': '5.766', 'learning_rate': '2.241e-05', 'epoch': '1.657'}                                                                                                                 
{'loss': '0.2246', 'grad_norm': '4.466', 'learning_rate': '2.225e-05', 'epoch': '1.667'}                                                                                                                
{'loss': '0.1847', 'grad_norm': '3.776', 'learning_rate': '2.21e-05', 'epoch': '1.676'}                                                                                                                 
{'loss': '0.2422', 'grad_norm': '5.577', 'learning_rate': '2.194e-05', 'epoch': '1.685'}
{'loss': '0.2764', 'grad_norm': '5.555', 'learning_rate': '2.179e-05', 'epoch': '1.695'}                                                                                                                
{'loss': '0.2317', 'grad_norm': '5.617', 'learning_rate': '2.163e-05', 'epoch': '1.704'}                                                                                                                
{'loss': '0.1851', 'grad_norm': '4.34', 'learning_rate': '2.147e-05', 'epoch': '1.713'}                                                                                                                 
{'loss': '0.2471', 'grad_norm': '6.611', 'learning_rate': '2.132e-05', 'epoch': '1.723'}                                                                                                                
{'loss': '0.2029', 'grad_norm': '5.777', 'learning_rate': '2.116e-05', 'epoch': '1.732'}                                                                                                                
{'loss': '0.2254', 'grad_norm': '4.205', 'learning_rate': '2.1e-05', 'epoch': '1.742'}                                                                                                                  
{'loss': '0.263', 'grad_norm': '6.431', 'learning_rate': '2.085e-05', 'epoch': '1.751'}                                                                                                                 
{'loss': '0.2805', 'grad_norm': '6.294', 'learning_rate': '2.069e-05', 'epoch': '1.76'}                                                                                                                 
{'loss': '0.1962', 'grad_norm': '5.2', 'learning_rate': '2.054e-05', 'epoch': '1.77'}                                                                                                                   
{'loss': '0.1919', 'grad_norm': '6.238', 'learning_rate': '2.038e-05', 'epoch': '1.779'}                                                                                                                
{'loss': '0.2545', 'grad_norm': '6.313', 'learning_rate': '2.022e-05', 'epoch': '1.788'}                                                                                                                
{'loss': '0.2327', 'grad_norm': '5.025', 'learning_rate': '2.007e-05', 'epoch': '1.798'}                                                                                                                
{'loss': '0.261', 'grad_norm': '5.849', 'learning_rate': '1.991e-05', 'epoch': '1.807'}                                                                                                                 
{'loss': '0.227', 'grad_norm': '4.603', 'learning_rate': '1.976e-05', 'epoch': '1.816'}                                                                                                                 
{'loss': '0.1719', 'grad_norm': '3.866', 'learning_rate': '1.96e-05', 'epoch': '1.826'}                                                                                                                 
{'loss': '0.1799', 'grad_norm': '3.998', 'learning_rate': '1.944e-05', 'epoch': '1.835'}                                                                                                                
{'loss': '0.2204', 'grad_norm': '4.487', 'learning_rate': '1.929e-05', 'epoch': '1.845'}                                                                                                                
{'loss': '0.1982', 'grad_norm': '4.977', 'learning_rate': '1.913e-05', 'epoch': '1.854'}                                                                                                                
{'loss': '0.2525', 'grad_norm': '4.612', 'learning_rate': '1.898e-05', 'epoch': '1.863'}                                                                                                                
{'loss': '0.2368', 'grad_norm': '5.168', 'learning_rate': '1.882e-05', 'epoch': '1.873'}
{'loss': '0.2264', 'grad_norm': '6.063', 'learning_rate': '1.866e-05', 'epoch': '1.882'}                                                                                                                
{'loss': '0.208', 'grad_norm': '3.693', 'learning_rate': '1.851e-05', 'epoch': '1.891'}                                                                                                                 
{'loss': '0.25', 'grad_norm': '4.136', 'learning_rate': '1.835e-05', 'epoch': '1.901'}                                                                                                                  
{'loss': '0.2501', 'grad_norm': '5.185', 'learning_rate': '1.82e-05', 'epoch': '1.91'}                                                                                                                  
{'loss': '0.2155', 'grad_norm': '5.784', 'learning_rate': '1.804e-05', 'epoch': '1.919'}                                                                                                                
{'loss': '0.2716', 'grad_norm': '5.866', 'learning_rate': '1.788e-05', 'epoch': '1.929'}                                                                                                                
{'loss': '0.2007', 'grad_norm': '5.555', 'learning_rate': '1.773e-05', 'epoch': '1.938'}                                                                                                                
{'loss': '0.2234', 'grad_norm': '5.757', 'learning_rate': '1.757e-05', 'epoch': '1.948'}                                                                                                                
{'loss': '0.2077', 'grad_norm': '4.216', 'learning_rate': '1.742e-05', 'epoch': '1.957'}                                                                                                                
{'loss': '0.2316', 'grad_norm': '4.742', 'learning_rate': '1.726e-05', 'epoch': '1.966'}                                                                                                                
{'loss': '0.184', 'grad_norm': '4.977', 'learning_rate': '1.71e-05', 'epoch': '1.976'}                                                                                                                  
{'loss': '0.1936', 'grad_norm': '7.238', 'learning_rate': '1.695e-05', 'epoch': '1.985'}                                                                                                                
{'loss': '0.1765', 'grad_norm': '5.063', 'learning_rate': '1.679e-05', 'epoch': '1.994'}                                                                                                                
{'loss': '0.2047', 'grad_norm': '5.255', 'learning_rate': '1.664e-05', 'epoch': '2.004'}                                                                                                                
{'loss': '0.2069', 'grad_norm': '5.119', 'learning_rate': '1.648e-05', 'epoch': '2.013'}                                                                                                                
{'loss': '0.18', 'grad_norm': '4.875', 'learning_rate': '1.632e-05', 'epoch': '2.022'}                                                                                                                  
{'loss': '0.274', 'grad_norm': '4.896', 'learning_rate': '1.617e-05', 'epoch': '2.032'}                                                                                                                 
{'loss': '0.1926', 'grad_norm': '6.066', 'learning_rate': '1.601e-05', 'epoch': '2.041'}                                                                                                                
{'loss': '0.201', 'grad_norm': '4.212', 'learning_rate': '1.586e-05', 'epoch': '2.051'}                                                                                                                 
{'loss': '0.2514', 'grad_norm': '5.539', 'learning_rate': '1.57e-05', 'epoch': '2.06'}
{'loss': '0.1669', 'grad_norm': '4.711', 'learning_rate': '1.554e-05', 'epoch': '2.069'}                                                                                                                
{'loss': '0.2185', 'grad_norm': '5.83', 'learning_rate': '1.539e-05', 'epoch': '2.079'}                                                                                                                 
{'loss': '0.1854', 'grad_norm': '5.272', 'learning_rate': '1.523e-05', 'epoch': '2.088'}                                                                                                                
{'loss': '0.2092', 'grad_norm': '3.786', 'learning_rate': '1.507e-05', 'epoch': '2.097'}                                                                                                                
{'loss': '0.2254', 'grad_norm': '5.144', 'learning_rate': '1.492e-05', 'epoch': '2.107'}                                                                                                                
{'loss': '0.1442', 'grad_norm': '5.335', 'learning_rate': '1.476e-05', 'epoch': '2.116'}                                                                                                                
{'loss': '0.1641', 'grad_norm': '4.393', 'learning_rate': '1.461e-05', 'epoch': '2.125'}                                                                                                                
{'loss': '0.2081', 'grad_norm': '4.005', 'learning_rate': '1.445e-05', 'epoch': '2.135'}                                                                                                                
{'loss': '0.2172', 'grad_norm': '5.311', 'learning_rate': '1.429e-05', 'epoch': '2.144'}                                                                                                                
{'loss': '0.1849', 'grad_norm': '4.394', 'learning_rate': '1.414e-05', 'epoch': '2.154'}                                                                                                                
{'loss': '0.2001', 'grad_norm': '4.624', 'learning_rate': '1.398e-05', 'epoch': '2.163'}                                                                                                                
{'loss': '0.1831', 'grad_norm': '6.261', 'learning_rate': '1.383e-05', 'epoch': '2.172'}                                                                                                                
{'loss': '0.2178', 'grad_norm': '4.371', 'learning_rate': '1.367e-05', 'epoch': '2.182'}                                                                                                                
{'loss': '0.2254', 'grad_norm': '5.828', 'learning_rate': '1.351e-05', 'epoch': '2.191'}                                                                                                                
{'loss': '0.2235', 'grad_norm': '5.727', 'learning_rate': '1.336e-05', 'epoch': '2.2'}                                                                                                                  
{'loss': '0.2663', 'grad_norm': '4.7', 'learning_rate': '1.32e-05', 'epoch': '2.21'}                                                                                                                    
{'loss': '0.23', 'grad_norm': '4.937', 'learning_rate': '1.305e-05', 'epoch': '2.219'}                                                                                                                  
{'loss': '0.2455', 'grad_norm': '5.134', 'learning_rate': '1.289e-05', 'epoch': '2.228'}                                                                                                                
{'loss': '0.193', 'grad_norm': '3.816', 'learning_rate': '1.273e-05', 'epoch': '2.238'}                                                                                                                 
{'loss': '0.188', 'grad_norm': '3.862', 'learning_rate': '1.258e-05', 'epoch': '2.247'} 
{'loss': '0.1764', 'grad_norm': '4.306', 'learning_rate': '1.242e-05', 'epoch': '2.257'}                                                                                                                
{'loss': '0.2132', 'grad_norm': '3.945', 'learning_rate': '1.227e-05', 'epoch': '2.266'}                                                                                                                
{'loss': '0.2099', 'grad_norm': '6.252', 'learning_rate': '1.211e-05', 'epoch': '2.275'}                                                                                                                
{'loss': '0.1949', 'grad_norm': '5.961', 'learning_rate': '1.195e-05', 'epoch': '2.285'}                                                                                                                
{'loss': '0.1879', 'grad_norm': '4.573', 'learning_rate': '1.18e-05', 'epoch': '2.294'}                                                                                                                 
{'loss': '0.1722', 'grad_norm': '4.117', 'learning_rate': '1.164e-05', 'epoch': '2.303'}                                                                                                                
{'loss': '0.1977', 'grad_norm': '4.126', 'learning_rate': '1.149e-05', 'epoch': '2.313'}                                                                                                                
{'loss': '0.1907', 'grad_norm': '6.799', 'learning_rate': '1.133e-05', 'epoch': '2.322'}                                                                                                                
{'loss': '0.2228', 'grad_norm': '5.055', 'learning_rate': '1.117e-05', 'epoch': '2.331'}                                                                                                                
{'loss': '0.1897', 'grad_norm': '4.394', 'learning_rate': '1.102e-05', 'epoch': '2.341'}                                                                                                                
{'loss': '0.1889', 'grad_norm': '4.265', 'learning_rate': '1.086e-05', 'epoch': '2.35'}                                                                                                                 
{'loss': '0.1617', 'grad_norm': '4.446', 'learning_rate': '1.071e-05', 'epoch': '2.36'}                                                                                                                 
{'loss': '0.2556', 'grad_norm': '4.729', 'learning_rate': '1.055e-05', 'epoch': '2.369'}                                                                                                                
{'loss': '0.248', 'grad_norm': '6.149', 'learning_rate': '1.039e-05', 'epoch': '2.378'}                                                                                                                 
{'loss': '0.1509', 'grad_norm': '7.281', 'learning_rate': '1.024e-05', 'epoch': '2.388'}                                                                                                                
{'loss': '0.1983', 'grad_norm': '4.58', 'learning_rate': '1.008e-05', 'epoch': '2.397'}                                                                                                                 
{'loss': '0.1928', 'grad_norm': '7.214', 'learning_rate': '9.925e-06', 'epoch': '2.406'}                                                                                                                
{'loss': '0.2063', 'grad_norm': '5.405', 'learning_rate': '9.769e-06', 'epoch': '2.416'}                                                                                                                
{'loss': '0.2058', 'grad_norm': '3.796', 'learning_rate': '9.613e-06', 'epoch': '2.425'}                                                                                                                
{'loss': '0.2054', 'grad_norm': '5.951', 'learning_rate': '9.457e-06', 'epoch': '2.434'}
{'loss': '0.2279', 'grad_norm': '6.773', 'learning_rate': '9.301e-06', 'epoch': '2.444'}                                                                                                                
{'loss': '0.1894', 'grad_norm': '5.899', 'learning_rate': '9.145e-06', 'epoch': '2.453'}                                                                                                                
{'loss': '0.2472', 'grad_norm': '6.389', 'learning_rate': '8.989e-06', 'epoch': '2.463'}                                                                                                                
{'loss': '0.1958', 'grad_norm': '5.855', 'learning_rate': '8.833e-06', 'epoch': '2.472'}                                                                                                                
{'loss': '0.2104', 'grad_norm': '4.654', 'learning_rate': '8.677e-06', 'epoch': '2.481'}                                                                                                                
{'loss': '0.1702', 'grad_norm': '3.622', 'learning_rate': '8.521e-06', 'epoch': '2.491'}                                                                                                                
{'loss': '0.2705', 'grad_norm': '7.65', 'learning_rate': '8.365e-06', 'epoch': '2.5'}                                                                                                                   
{'loss': '0.2188', 'grad_norm': '5.197', 'learning_rate': '8.208e-06', 'epoch': '2.509'}                                                                                                                
{'loss': '0.1869', 'grad_norm': '5.989', 'learning_rate': '8.052e-06', 'epoch': '2.519'}                                                                                                                
{'loss': '0.1778', 'grad_norm': '5.863', 'learning_rate': '7.896e-06', 'epoch': '2.528'}                                                                                                                
{'loss': '0.2348', 'grad_norm': '7.134', 'learning_rate': '7.74e-06', 'epoch': '2.537'}                                                                                                                 
{'loss': '0.21', 'grad_norm': '5.22', 'learning_rate': '7.584e-06', 'epoch': '2.547'}                                                                                                                   
{'loss': '0.1998', 'grad_norm': '5.583', 'learning_rate': '7.428e-06', 'epoch': '2.556'}                                                                                                                
{'loss': '0.1876', 'grad_norm': '5.378', 'learning_rate': '7.272e-06', 'epoch': '2.566'}                                                                                                                
{'loss': '0.1969', 'grad_norm': '5.219', 'learning_rate': '7.116e-06', 'epoch': '2.575'}                                                                                                                
{'loss': '0.1552', 'grad_norm': '4.443', 'learning_rate': '6.96e-06', 'epoch': '2.584'}                                                                                                                 
{'loss': '0.1658', 'grad_norm': '4.894', 'learning_rate': '6.804e-06', 'epoch': '2.594'}                                                                                                                
{'loss': '0.2021', 'grad_norm': '3.783', 'learning_rate': '6.648e-06', 'epoch': '2.603'}                                                                                                                
{'loss': '0.1728', 'grad_norm': '4.696', 'learning_rate': '6.492e-06', 'epoch': '2.612'}                                                                                                                
{'loss': '0.2416', 'grad_norm': '6.873', 'learning_rate': '6.336e-06', 'epoch': '2.622'}
{'loss': '0.1829', 'grad_norm': '4.591', 'learning_rate': '6.18e-06', 'epoch': '2.631'}                                                                                                                 
{'loss': '0.2576', 'grad_norm': '5.382', 'learning_rate': '6.024e-06', 'epoch': '2.64'}                                                                                                                 
{'loss': '0.2377', 'grad_norm': '4.487', 'learning_rate': '5.868e-06', 'epoch': '2.65'}                                                                                                                 
{'loss': '0.2461', 'grad_norm': '5.191', 'learning_rate': '5.712e-06', 'epoch': '2.659'}                                                                                                                
{'loss': '0.1764', 'grad_norm': '4.448', 'learning_rate': '5.556e-06', 'epoch': '2.669'}                                                                                                                
{'loss': '0.2', 'grad_norm': '5.439', 'learning_rate': '5.4e-06', 'epoch': '2.678'}                                                                                                                     
{'loss': '0.2123', 'grad_norm': '3.979', 'learning_rate': '5.243e-06', 'epoch': '2.687'}                                                                                                                
{'loss': '0.2877', 'grad_norm': '6.817', 'learning_rate': '5.087e-06', 'epoch': '2.697'}                                                                                                                
{'loss': '0.2304', 'grad_norm': '4.126', 'learning_rate': '4.931e-06', 'epoch': '2.706'}                                                                                                                
{'loss': '0.2387', 'grad_norm': '5.058', 'learning_rate': '4.775e-06', 'epoch': '2.715'}                                                                                                                
{'loss': '0.2069', 'grad_norm': '5.575', 'learning_rate': '4.619e-06', 'epoch': '2.725'}                                                                                                                
{'loss': '0.2153', 'grad_norm': '7.289', 'learning_rate': '4.463e-06', 'epoch': '2.734'}                                                                                                                
{'loss': '0.1825', 'grad_norm': '4.073', 'learning_rate': '4.307e-06', 'epoch': '2.743'}                                                                                                                
{'loss': '0.2496', 'grad_norm': '6.641', 'learning_rate': '4.151e-06', 'epoch': '2.753'}                                                                                                                
{'loss': '0.1622', 'grad_norm': '6.771', 'learning_rate': '3.995e-06', 'epoch': '2.762'}                                                                                                                
{'loss': '0.2399', 'grad_norm': '6.666', 'learning_rate': '3.839e-06', 'epoch': '2.772'}                                                                                                                
{'loss': '0.2177', 'grad_norm': '6.191', 'learning_rate': '3.683e-06', 'epoch': '2.781'}                                                                                                                
{'loss': '0.2316', 'grad_norm': '7.507', 'learning_rate': '3.527e-06', 'epoch': '2.79'}                                                                                                                 
{'loss': '0.2059', 'grad_norm': '5.521', 'learning_rate': '3.371e-06', 'epoch': '2.8'}                                                                                                                  
{'loss': '0.2197', 'grad_norm': '5.052', 'learning_rate': '3.215e-06', 'epoch': '2.809'}
{'loss': '0.2162', 'grad_norm': '3.343', 'learning_rate': '3.059e-06', 'epoch': '2.818'}                                                                                                                
{'loss': '0.2317', 'grad_norm': '5.079', 'learning_rate': '2.903e-06', 'epoch': '2.828'}                                                                                                                
{'loss': '0.1478', 'grad_norm': '4.241', 'learning_rate': '2.747e-06', 'epoch': '2.837'}                                                                                                                
{'loss': '0.2269', 'grad_norm': '4.347', 'learning_rate': '2.591e-06', 'epoch': '2.846'}                                                                                                                
{'loss': '0.1868', 'grad_norm': '4.118', 'learning_rate': '2.434e-06', 'epoch': '2.856'}                                                                                                                
{'loss': '0.1762', 'grad_norm': '6.527', 'learning_rate': '2.278e-06', 'epoch': '2.865'}                                                                                                                
{'loss': '0.1947', 'grad_norm': '4.438', 'learning_rate': '2.122e-06', 'epoch': '2.875'}                                                                                                                
{'loss': '0.224', 'grad_norm': '3.492', 'learning_rate': '1.966e-06', 'epoch': '2.884'}                                                                                                                 
{'loss': '0.1719', 'grad_norm': '4.559', 'learning_rate': '1.81e-06', 'epoch': '2.893'}                                                                                                                 
{'loss': '0.2329', 'grad_norm': '7.519', 'learning_rate': '1.654e-06', 'epoch': '2.903'}                                                                                                                
{'loss': '0.2101', 'grad_norm': '6.543', 'learning_rate': '1.498e-06', 'epoch': '2.912'}                                                                                                                
{'loss': '0.2466', 'grad_norm': '6.354', 'learning_rate': '1.342e-06', 'epoch': '2.921'}                                                                                                                
{'loss': '0.1966', 'grad_norm': '4.231', 'learning_rate': '1.186e-06', 'epoch': '2.931'}                                                                                                                
{'loss': '0.2004', 'grad_norm': '5.989', 'learning_rate': '1.03e-06', 'epoch': '2.94'}                                                                                                                  
{'loss': '0.1943', 'grad_norm': '6.676', 'learning_rate': '8.739e-07', 'epoch': '2.949'}                                                                                                                
{'loss': '0.2185', 'grad_norm': '4.27', 'learning_rate': '7.179e-07', 'epoch': '2.959'}                                                                                                                 
{'loss': '0.194', 'grad_norm': '5.157', 'learning_rate': '5.618e-07', 'epoch': '2.968'}                                                                                                                 
{'loss': '0.1127', 'grad_norm': '4.751', 'learning_rate': '4.057e-07', 'epoch': '2.978'}                                                                                                                
{'loss': '0.2266', 'grad_norm': '4.881', 'learning_rate': '2.497e-07', 'epoch': '2.987'}                                                                                                                
{'loss': '0.2121', 'grad_norm': '4.487', 'learning_rate': '9.363e-08', 'epoch': '2.996'}
'''


def parse_log(raw_text: str):
    pattern = re.compile(
        r"\{'loss': '([^']+)', 'grad_norm': '([^']+)', 'learning_rate': '([^']+)', 'epoch': '([^']+)'}"
    )
    rows = []
    for loss, grad_norm, learning_rate, epoch in pattern.findall(raw_text):
        rows.append(
            {
                "loss": float(loss),
                "grad_norm": float(grad_norm),
                "learning_rate": float(learning_rate),
                "epoch": float(epoch),
            }
        )
    return rows


def _font(size: int, bold: bool = False):
    # Use a dependable default font available in Pillow.
    return ImageFont.load_default()


def _value_to_y(value: float, vmin: float, vmax: float, top: int, bottom: int):
    if math.isclose(vmax, vmin):
        return (top + bottom) / 2
    return bottom - (value - vmin) / (vmax - vmin) * (bottom - top)


def _draw_panel(draw, box, title, ylabel, xs, ys, color, fill_color, log_scale=False, extra_label=None):
    left, top, right, bottom = box
    draw.rounded_rectangle(box, radius=24, fill=(255, 255, 255), outline=(226, 232, 240), width=2)

    title_font = _font(18, True)
    text_font = _font(12)
    draw.text((left + 20, top + 16), title, fill=(15, 23, 42), font=title_font)
    draw.text((left + 20, top + 44), ylabel, fill=(71, 85, 105), font=text_font)

    chart_left = left + 68
    chart_top = top + 64
    chart_right = right - 24
    chart_bottom = bottom - 48

    # grid
    for i in range(6):
        y = chart_top + (chart_bottom - chart_top) * i / 5
        draw.line((chart_left, y, chart_right, y), fill=(226, 232, 240), width=1)

    for i in range(6):
        x = chart_left + (chart_right - chart_left) * i / 5
        draw.line((x, chart_top, x, chart_bottom), fill=(241, 245, 249), width=1)

    xs = [float(v) for v in xs]
    ys = [float(v) for v in ys]
    x_min, x_max = float(min(xs)), float(max(xs))
    if log_scale:
        plot_vals = [float(math.log10(v)) if v > 0 else -12.0 for v in ys]
        y_min, y_max = float(min(plot_vals)), float(max(plot_vals))
    else:
        plot_vals = [float(v) for v in ys]
        y_min, y_max = float(min(plot_vals)), float(max(plot_vals))

    x_span = float(x_max - x_min) if not math.isclose(x_max, x_min) else 1.0

    points = []
    for x, y in zip(xs, plot_vals):
        px = float(chart_left + (x - x_min) / x_span * (chart_right - chart_left))
        py = float(_value_to_y(float(y), y_min, y_max, chart_top, chart_bottom))
        points.append((px, py))

    if len(points) > 1:
        draw.line(points, fill=color, width=4, joint="curve")

    for px, py in points[::max(1, len(points) // 18)]:
        r = 4
        draw.ellipse((px - r, py - r, px + r, py + r), fill=fill_color, outline=color)

    # axis labels
    min_font = _font(11)
    draw.text((chart_left - 8, chart_bottom + 8), f"{x_min:.2f}", fill=(100, 116, 139), font=min_font)
    draw.text((chart_right - 30, chart_bottom + 8), f"{x_max:.2f}", fill=(100, 116, 139), font=min_font)
    draw.text((left + 12, chart_top - 6), f"{y_max:.4g}", fill=(100, 116, 139), font=min_font)
    draw.text((left + 12, chart_bottom - 8), f"{y_min:.4g}", fill=(100, 116, 139), font=min_font)

    if extra_label:
        draw.text((right - 220, top + 18), extra_label, fill=(100, 116, 139), font=min_font)


def plot_metrics(rows, output_path: Path):
    epochs = [r["epoch"] for r in rows]
    losses = [r["loss"] for r in rows]
    grad_norms = [r["grad_norm"] for r in rows]
    learning_rates = [r["learning_rate"] for r in rows]

    width, height = 1600, 1500
    image = Image.new("RGB", (width, height), (248, 250, 252))
    draw = ImageDraw.Draw(image)

    title_font = _font(22, True)
    subtitle_font = _font(13)
    draw.text((50, 28), "Training Metrics Overview", fill=(15, 23, 42), font=title_font)
    draw.text(
        (50, 60),
        f"Samples: {len(rows)}   |   Epoch range: {min(epochs):.2f} → {max(epochs):.2f}",
        fill=(71, 85, 105),
        font=subtitle_font,
    )

    panel_h = 430
    gaps = 34
    left = 40
    right = width - 40
    top1 = 100
    box1 = (left, top1, right, top1 + panel_h)
    box2 = (left, top1 + panel_h + gaps, right, top1 + 2 * panel_h + gaps)
    box3 = (left, top1 + 2 * (panel_h + gaps), right, top1 + 3 * panel_h + 2 * gaps)

    _draw_panel(draw, box1, "Loss Curve", "loss", epochs, losses, (37, 99, 235), (191, 219, 254), extra_label="Lower is better")
    _draw_panel(draw, box2, "Gradient Norm", "grad_norm", epochs, grad_norms, (220, 38, 38), (254, 202, 202), extra_label="Watch for spikes")
    _draw_panel(
        draw,
        box3,
        "Learning Rate (log scale)",
        "learning_rate",
        epochs,
        learning_rates,
        (5, 150, 105),
        (167, 243, 208),
        log_scale=True,
        extra_label="Warmup / decay trend",
    )

    footer_font = _font(12)
    draw.text((50, height - 34), "Generated from training logs in data.json", fill=(100, 116, 139), font=footer_font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    image.show()


def main():
    rows = parse_log(RAW_LOG)
    if not rows:
        raise RuntimeError("No metric rows were parsed from RAW_LOG")

    output_path = Path(__file__).with_name("training_metrics.png")
    plot_metrics(rows, output_path)
    print(f"Saved plot to: {output_path}")


if __name__ == "__main__":
    main()

