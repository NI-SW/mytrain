import math
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


RAW_LOG = r'''
{'loss': '0.6138', 'grad_norm': '2.784', 'learning_rate': '4.987e-05', 'epoch': '0.009524'}                                                                                                             
{'loss': '0.6956', 'grad_norm': '2.465', 'learning_rate': '4.971e-05', 'epoch': '0.01905'}                                                                                                              
{'loss': '0.6725', 'grad_norm': '2.518', 'learning_rate': '4.956e-05', 'epoch': '0.02857'}                                                                                                              
{'loss': '0.5863', 'grad_norm': '2.769', 'learning_rate': '4.94e-05', 'epoch': '0.0381'}                                                                                                                
{'loss': '0.5771', 'grad_norm': '2.105', 'learning_rate': '4.924e-05', 'epoch': '0.04762'}                                                                                                              
{'loss': '0.5696', 'grad_norm': '1.756', 'learning_rate': '4.908e-05', 'epoch': '0.05714'}                                                                                                              
{'loss': '0.5537', 'grad_norm': '3.269', 'learning_rate': '4.892e-05', 'epoch': '0.06667'}                                                                                                              
{'loss': '0.5103', 'grad_norm': '2.081', 'learning_rate': '4.876e-05', 'epoch': '0.07619'}                                                                                                              
{'loss': '0.4871', 'grad_norm': '2.193', 'learning_rate': '4.86e-05', 'epoch': '0.08571'}                                                                                                               
{'loss': '0.4372', 'grad_norm': '2.256', 'learning_rate': '4.844e-05', 'epoch': '0.09524'}                                                                                                              
{'loss': '0.5399', 'grad_norm': '2.33', 'learning_rate': '4.829e-05', 'epoch': '0.1048'}                                                                                                                
{'loss': '0.4212', 'grad_norm': '2.354', 'learning_rate': '4.813e-05', 'epoch': '0.1143'}                                                                                                               
{'loss': '0.4032', 'grad_norm': '2.205', 'learning_rate': '4.797e-05', 'epoch': '0.1238'}                                                                                                               
{'loss': '0.3867', 'grad_norm': '2.294', 'learning_rate': '4.781e-05', 'epoch': '0.1333'}                                                                                                               
{'loss': '0.3839', 'grad_norm': '2.104', 'learning_rate': '4.765e-05', 'epoch': '0.1429'}                                                                                                               
{'loss': '0.3748', 'grad_norm': '2.358', 'learning_rate': '4.749e-05', 'epoch': '0.1524'}                                                                                                               
{'loss': '0.4137', 'grad_norm': '3.505', 'learning_rate': '4.733e-05', 'epoch': '0.1619'}                                                                                                               
{'loss': '0.3756', 'grad_norm': '2.983', 'learning_rate': '4.717e-05', 'epoch': '0.1714'}                                                                                                               
{'loss': '0.4095', 'grad_norm': '2.772', 'learning_rate': '4.702e-05', 'epoch': '0.181'}                                                                                                                
{'loss': '0.3261', 'grad_norm': '2.689', 'learning_rate': '4.686e-05', 'epoch': '0.1905'}
{'loss': '0.3405', 'grad_norm': '3.44', 'learning_rate': '4.67e-05', 'epoch': '0.2'}                                                                                                                    
{'loss': '0.3346', 'grad_norm': '2.258', 'learning_rate': '4.654e-05', 'epoch': '0.2095'}                                                                                                               
{'loss': '0.3695', 'grad_norm': '3.38', 'learning_rate': '4.638e-05', 'epoch': '0.219'}                                                                                                                 
{'loss': '0.3492', 'grad_norm': '3.229', 'learning_rate': '4.622e-05', 'epoch': '0.2286'}                                                                                                               
{'loss': '0.3192', 'grad_norm': '3.048', 'learning_rate': '4.606e-05', 'epoch': '0.2381'}                                                                                                               
{'loss': '0.3295', 'grad_norm': '3.035', 'learning_rate': '4.59e-05', 'epoch': '0.2476'}                                                                                                                
{'loss': '0.3199', 'grad_norm': '3.484', 'learning_rate': '4.575e-05', 'epoch': '0.2571'}                                                                                                               
{'loss': '0.2909', 'grad_norm': '3.678', 'learning_rate': '4.559e-05', 'epoch': '0.2667'}                                                                                                               
{'loss': '0.3103', 'grad_norm': '3.375', 'learning_rate': '4.543e-05', 'epoch': '0.2762'}                                                                                                               
{'loss': '0.3313', 'grad_norm': '4.119', 'learning_rate': '4.527e-05', 'epoch': '0.2857'}                                                                                                               
{'loss': '0.3222', 'grad_norm': '3.222', 'learning_rate': '4.511e-05', 'epoch': '0.2952'}                                                                                                               
{'loss': '0.3761', 'grad_norm': '3.992', 'learning_rate': '4.495e-05', 'epoch': '0.3048'}                                                                                                               
{'loss': '0.2674', 'grad_norm': '3.609', 'learning_rate': '4.479e-05', 'epoch': '0.3143'}                                                                                                               
{'loss': '0.3306', 'grad_norm': '4.572', 'learning_rate': '4.463e-05', 'epoch': '0.3238'}                                                                                                               
{'loss': '0.2557', 'grad_norm': '2.899', 'learning_rate': '4.448e-05', 'epoch': '0.3333'}                                                                                                               
{'loss': '0.2826', 'grad_norm': '4.493', 'learning_rate': '4.432e-05', 'epoch': '0.3429'}                                                                                                               
{'loss': '0.3138', 'grad_norm': '2.656', 'learning_rate': '4.416e-05', 'epoch': '0.3524'}                                                                                                               
{'loss': '0.296', 'grad_norm': '3.874', 'learning_rate': '4.4e-05', 'epoch': '0.3619'}                                                                                                                  
{'loss': '0.2986', 'grad_norm': '3.633', 'learning_rate': '4.384e-05', 'epoch': '0.3714'}                                                                                                               
{'loss': '0.2854', 'grad_norm': '4.319', 'learning_rate': '4.368e-05', 'epoch': '0.381'}
{'loss': '0.2526', 'grad_norm': '3.516', 'learning_rate': '4.352e-05', 'epoch': '0.3905'}                                                                                                               
{'loss': '0.3153', 'grad_norm': '3.602', 'learning_rate': '4.337e-05', 'epoch': '0.4'}                                                                                                                  
{'loss': '0.2388', 'grad_norm': '3.559', 'learning_rate': '4.321e-05', 'epoch': '0.4095'}                                                                                                               
{'loss': '0.2768', 'grad_norm': '4.404', 'learning_rate': '4.305e-05', 'epoch': '0.419'}                                                                                                                
{'loss': '0.2791', 'grad_norm': '4.254', 'learning_rate': '4.289e-05', 'epoch': '0.4286'}                                                                                                               
{'loss': '0.2955', 'grad_norm': '3.84', 'learning_rate': '4.273e-05', 'epoch': '0.4381'}                                                                                                                
{'loss': '0.2841', 'grad_norm': '5.717', 'learning_rate': '4.257e-05', 'epoch': '0.4476'}                                                                                                               
{'loss': '0.257', 'grad_norm': '3.687', 'learning_rate': '4.241e-05', 'epoch': '0.4571'}                                                                                                                
{'loss': '0.3088', 'grad_norm': '3.976', 'learning_rate': '4.225e-05', 'epoch': '0.4667'}                                                                                                               
{'loss': '0.2815', 'grad_norm': '4.43', 'learning_rate': '4.21e-05', 'epoch': '0.4762'}                                                                                                                 
{'loss': '0.2357', 'grad_norm': '5.031', 'learning_rate': '4.194e-05', 'epoch': '0.4857'}                                                                                                               
{'loss': '0.2527', 'grad_norm': '3.733', 'learning_rate': '4.178e-05', 'epoch': '0.4952'}                                                                                                               
{'loss': '0.2672', 'grad_norm': '3.72', 'learning_rate': '4.162e-05', 'epoch': '0.5048'}                                                                                                                
{'loss': '0.2254', 'grad_norm': '3.657', 'learning_rate': '4.146e-05', 'epoch': '0.5143'}                                                                                                               
{'loss': '0.235', 'grad_norm': '3.784', 'learning_rate': '4.13e-05', 'epoch': '0.5238'}                                                                                                                 
{'loss': '0.2635', 'grad_norm': '4.44', 'learning_rate': '4.114e-05', 'epoch': '0.5333'}                                                                                                                
{'loss': '0.287', 'grad_norm': '3.7', 'learning_rate': '4.098e-05', 'epoch': '0.5429'}                                                                                                                  
{'loss': '0.3444', 'grad_norm': '4.856', 'learning_rate': '4.083e-05', 'epoch': '0.5524'}                                                                                                               
{'loss': '0.3176', 'grad_norm': '5.894', 'learning_rate': '4.067e-05', 'epoch': '0.5619'}                                                                                                               
{'loss': '0.233', 'grad_norm': '4.16', 'learning_rate': '4.051e-05', 'epoch': '0.5714'}
{'loss': '0.2441', 'grad_norm': '3.744', 'learning_rate': '4.035e-05', 'epoch': '0.581'}                                                                                                                
{'loss': '0.2953', 'grad_norm': '4.167', 'learning_rate': '4.019e-05', 'epoch': '0.5905'}                                                                                                               
{'loss': '0.2118', 'grad_norm': '3.885', 'learning_rate': '4.003e-05', 'epoch': '0.6'}                                                                                                                  
{'loss': '0.1803', 'grad_norm': '3.565', 'learning_rate': '3.987e-05', 'epoch': '0.6095'}                                                                                                               
{'loss': '0.3572', 'grad_norm': '3.997', 'learning_rate': '3.971e-05', 'epoch': '0.619'}                                                                                                                
{'loss': '0.2632', 'grad_norm': '3.451', 'learning_rate': '3.956e-05', 'epoch': '0.6286'}                                                                                                               
{'loss': '0.2083', 'grad_norm': '4.503', 'learning_rate': '3.94e-05', 'epoch': '0.6381'}                                                                                                                
{'loss': '0.2481', 'grad_norm': '4.874', 'learning_rate': '3.924e-05', 'epoch': '0.6476'}                                                                                                               
{'loss': '0.2036', 'grad_norm': '3.429', 'learning_rate': '3.908e-05', 'epoch': '0.6571'}                                                                                                               
{'loss': '0.2661', 'grad_norm': '5.59', 'learning_rate': '3.892e-05', 'epoch': '0.6667'}                                                                                                                
{'loss': '0.2698', 'grad_norm': '4.416', 'learning_rate': '3.876e-05', 'epoch': '0.6762'}                                                                                                               
{'loss': '0.2397', 'grad_norm': '5.326', 'learning_rate': '3.86e-05', 'epoch': '0.6857'}                                                                                                                
{'loss': '0.2622', 'grad_norm': '4.434', 'learning_rate': '3.844e-05', 'epoch': '0.6952'}                                                                                                               
{'loss': '0.2659', 'grad_norm': '4.357', 'learning_rate': '3.829e-05', 'epoch': '0.7048'}                                                                                                               
{'loss': '0.2998', 'grad_norm': '4.868', 'learning_rate': '3.813e-05', 'epoch': '0.7143'}                                                                                                               
{'loss': '0.2527', 'grad_norm': '4.198', 'learning_rate': '3.797e-05', 'epoch': '0.7238'}                                                                                                               
{'loss': '0.2502', 'grad_norm': '3.687', 'learning_rate': '3.781e-05', 'epoch': '0.7333'}                                                                                                               
{'loss': '0.2232', 'grad_norm': '4.111', 'learning_rate': '3.765e-05', 'epoch': '0.7429'}                                                                                                               
{'loss': '0.2931', 'grad_norm': '7.529', 'learning_rate': '3.749e-05', 'epoch': '0.7524'}                                                                                                               
{'loss': '0.2488', 'grad_norm': '4.488', 'learning_rate': '3.733e-05', 'epoch': '0.7619'}
{'loss': '0.2097', 'grad_norm': '5.013', 'learning_rate': '3.717e-05', 'epoch': '0.7714'}                                                                                                               
{'loss': '0.2345', 'grad_norm': '3.118', 'learning_rate': '3.702e-05', 'epoch': '0.781'}                                                                                                                
{'loss': '0.2764', 'grad_norm': '4.825', 'learning_rate': '3.686e-05', 'epoch': '0.7905'}                                                                                                               
{'loss': '0.2083', 'grad_norm': '4.474', 'learning_rate': '3.67e-05', 'epoch': '0.8'}                                                                                                                   
{'loss': '0.2753', 'grad_norm': '3.831', 'learning_rate': '3.654e-05', 'epoch': '0.8095'}                                                                                                               
{'loss': '0.2422', 'grad_norm': '4.509', 'learning_rate': '3.638e-05', 'epoch': '0.819'}                                                                                                                
{'loss': '0.2429', 'grad_norm': '5.087', 'learning_rate': '3.622e-05', 'epoch': '0.8286'}                                                                                                               
{'loss': '0.2384', 'grad_norm': '4.796', 'learning_rate': '3.606e-05', 'epoch': '0.8381'}                                                                                                               
{'loss': '0.2735', 'grad_norm': '3.629', 'learning_rate': '3.59e-05', 'epoch': '0.8476'}                                                                                                                
{'loss': '0.2018', 'grad_norm': '4.718', 'learning_rate': '3.575e-05', 'epoch': '0.8571'}                                                                                                               
{'loss': '0.2105', 'grad_norm': '4.248', 'learning_rate': '3.559e-05', 'epoch': '0.8667'}                                                                                                               
{'loss': '0.1889', 'grad_norm': '4.874', 'learning_rate': '3.543e-05', 'epoch': '0.8762'}                                                                                                               
{'loss': '0.2055', 'grad_norm': '3.577', 'learning_rate': '3.527e-05', 'epoch': '0.8857'}                                                                                                               
{'loss': '0.2075', 'grad_norm': '3.717', 'learning_rate': '3.511e-05', 'epoch': '0.8952'}                                                                                                               
{'loss': '0.2937', 'grad_norm': '8.06', 'learning_rate': '3.495e-05', 'epoch': '0.9048'}                                                                                                                
{'loss': '0.2557', 'grad_norm': '5.392', 'learning_rate': '3.479e-05', 'epoch': '0.9143'}                                                                                                               
{'loss': '0.2329', 'grad_norm': '5.181', 'learning_rate': '3.463e-05', 'epoch': '0.9238'}                                                                                                               
{'loss': '0.2539', 'grad_norm': '4.491', 'learning_rate': '3.448e-05', 'epoch': '0.9333'}                                                                                                               
{'loss': '0.1993', 'grad_norm': '5.118', 'learning_rate': '3.432e-05', 'epoch': '0.9429'}                                                                                                               
{'loss': '0.2445', 'grad_norm': '3.584', 'learning_rate': '3.416e-05', 'epoch': '0.9524'}
{'loss': '0.2436', 'grad_norm': '6.679', 'learning_rate': '3.4e-05', 'epoch': '0.9619'}                                                                                                                 
{'loss': '0.2148', 'grad_norm': '4.204', 'learning_rate': '3.384e-05', 'epoch': '0.9714'}                                                                                                               
{'loss': '0.2248', 'grad_norm': '3.902', 'learning_rate': '3.368e-05', 'epoch': '0.981'}                                                                                                                
{'loss': '0.26', 'grad_norm': '6.077', 'learning_rate': '3.352e-05', 'epoch': '0.9905'}                                                                                                                 
{'loss': '0.2246', 'grad_norm': '3.727', 'learning_rate': '3.337e-05', 'epoch': '1'}                                                                                                                    
{'loss': '0.2186', 'grad_norm': '5.077', 'learning_rate': '3.321e-05', 'epoch': '1.01'}                                                                                                                 
{'loss': '0.2366', 'grad_norm': '6.041', 'learning_rate': '3.305e-05', 'epoch': '1.019'}                                                                                                                
{'loss': '0.21', 'grad_norm': '4.04', 'learning_rate': '3.289e-05', 'epoch': '1.029'}                                                                                                                   
{'loss': '0.2683', 'grad_norm': '5.095', 'learning_rate': '3.273e-05', 'epoch': '1.038'}                                                                                                                
{'loss': '0.2537', 'grad_norm': '4.489', 'learning_rate': '3.257e-05', 'epoch': '1.048'}                                                                                                                
{'loss': '0.226', 'grad_norm': '4.273', 'learning_rate': '3.241e-05', 'epoch': '1.057'}                                                                                                                 
{'loss': '0.2386', 'grad_norm': '3.82', 'learning_rate': '3.225e-05', 'epoch': '1.067'}                                                                                                                 
{'loss': '0.269', 'grad_norm': '3.947', 'learning_rate': '3.21e-05', 'epoch': '1.076'}                                                                                                                  
{'loss': '0.2269', 'grad_norm': '4.406', 'learning_rate': '3.194e-05', 'epoch': '1.086'}                                                                                                                
{'loss': '0.2807', 'grad_norm': '5.72', 'learning_rate': '3.178e-05', 'epoch': '1.095'}                                                                                                                 
{'loss': '0.2212', 'grad_norm': '4.639', 'learning_rate': '3.162e-05', 'epoch': '1.105'}                                                                                                                
{'loss': '0.2117', 'grad_norm': '6.016', 'learning_rate': '3.146e-05', 'epoch': '1.114'}                                                                                                                
{'loss': '0.2079', 'grad_norm': '4.559', 'learning_rate': '3.13e-05', 'epoch': '1.124'}                                                                                                                 
{'loss': '0.2342', 'grad_norm': '5.863', 'learning_rate': '3.114e-05', 'epoch': '1.133'}                                                                                                                
{'loss': '0.1703', 'grad_norm': '4.593', 'learning_rate': '3.098e-05', 'epoch': '1.143'}
{'loss': '0.1272', 'grad_norm': '3.139', 'learning_rate': '3.083e-05', 'epoch': '1.152'}                                                                                                                
{'loss': '0.2166', 'grad_norm': '5.698', 'learning_rate': '3.067e-05', 'epoch': '1.162'}                                                                                                                
{'loss': '0.2231', 'grad_norm': '4.605', 'learning_rate': '3.051e-05', 'epoch': '1.171'}                                                                                                                
{'loss': '0.2448', 'grad_norm': '5.718', 'learning_rate': '3.035e-05', 'epoch': '1.181'}                                                                                                                
{'loss': '0.2159', 'grad_norm': '5.354', 'learning_rate': '3.019e-05', 'epoch': '1.19'}                                                                                                                 
{'loss': '0.2234', 'grad_norm': '5.727', 'learning_rate': '3.003e-05', 'epoch': '1.2'}                                                                                                                  
{'loss': '0.2852', 'grad_norm': '5.297', 'learning_rate': '2.987e-05', 'epoch': '1.21'}                                                                                                                 
{'loss': '0.2067', 'grad_norm': '3.905', 'learning_rate': '2.971e-05', 'epoch': '1.219'}                                                                                                                
{'loss': '0.2017', 'grad_norm': '4.442', 'learning_rate': '2.956e-05', 'epoch': '1.229'}                                                                                                                
{'loss': '0.2095', 'grad_norm': '3.434', 'learning_rate': '2.94e-05', 'epoch': '1.238'}                                                                                                                 
{'loss': '0.2087', 'grad_norm': '5.178', 'learning_rate': '2.924e-05', 'epoch': '1.248'}                                                                                                                
{'loss': '0.2397', 'grad_norm': '4.266', 'learning_rate': '2.908e-05', 'epoch': '1.257'}                                                                                                                
{'loss': '0.2312', 'grad_norm': '5.781', 'learning_rate': '2.892e-05', 'epoch': '1.267'}                                                                                                                
{'loss': '0.2043', 'grad_norm': '4.946', 'learning_rate': '2.876e-05', 'epoch': '1.276'}                                                                                                                
{'loss': '0.1899', 'grad_norm': '4.409', 'learning_rate': '2.86e-05', 'epoch': '1.286'}                                                                                                                 
{'loss': '0.1985', 'grad_norm': '4.055', 'learning_rate': '2.844e-05', 'epoch': '1.295'}                                                                                                                
{'loss': '0.1974', 'grad_norm': '5.524', 'learning_rate': '2.829e-05', 'epoch': '1.305'}                                                                                                                
{'loss': '0.2268', 'grad_norm': '4.698', 'learning_rate': '2.813e-05', 'epoch': '1.314'}                                                                                                                
{'loss': '0.2491', 'grad_norm': '3.637', 'learning_rate': '2.797e-05', 'epoch': '1.324'}                                                                                                                
{'loss': '0.1726', 'grad_norm': '4.043', 'learning_rate': '2.781e-05', 'epoch': '1.333'}
{'loss': '0.259', 'grad_norm': '6.016', 'learning_rate': '2.765e-05', 'epoch': '1.343'}                                                                                                                 
{'loss': '0.2129', 'grad_norm': '3.611', 'learning_rate': '2.749e-05', 'epoch': '1.352'}                                                                                                                
{'loss': '0.2069', 'grad_norm': '5.714', 'learning_rate': '2.733e-05', 'epoch': '1.362'}                                                                                                                
{'loss': '0.1982', 'grad_norm': '3.213', 'learning_rate': '2.717e-05', 'epoch': '1.371'}                                                                                                                
{'loss': '0.2061', 'grad_norm': '4.443', 'learning_rate': '2.702e-05', 'epoch': '1.381'}                                                                                                                
{'loss': '0.1675', 'grad_norm': '2.951', 'learning_rate': '2.686e-05', 'epoch': '1.39'}                                                                                                                 
{'loss': '0.2184', 'grad_norm': '5.231', 'learning_rate': '2.67e-05', 'epoch': '1.4'}                                                                                                                   
{'loss': '0.2413', 'grad_norm': '4.683', 'learning_rate': '2.654e-05', 'epoch': '1.41'}                                                                                                                 
{'loss': '0.1919', 'grad_norm': '3.914', 'learning_rate': '2.638e-05', 'epoch': '1.419'}                                                                                                                
{'loss': '0.2452', 'grad_norm': '4.411', 'learning_rate': '2.622e-05', 'epoch': '1.429'}                                                                                                                
{'loss': '0.2428', 'grad_norm': '5.287', 'learning_rate': '2.606e-05', 'epoch': '1.438'}                                                                                                                
{'loss': '0.2201', 'grad_norm': '6.074', 'learning_rate': '2.59e-05', 'epoch': '1.448'}                                                                                                                 
{'loss': '0.2304', 'grad_norm': '3.846', 'learning_rate': '2.575e-05', 'epoch': '1.457'}                                                                                                                
{'loss': '0.216', 'grad_norm': '5.261', 'learning_rate': '2.559e-05', 'epoch': '1.467'}                                                                                                                 
{'loss': '0.194', 'grad_norm': '4.359', 'learning_rate': '2.543e-05', 'epoch': '1.476'}                                                                                                                 
{'loss': '0.1941', 'grad_norm': '5.853', 'learning_rate': '2.527e-05', 'epoch': '1.486'}                                                                                                                
{'loss': '0.2491', 'grad_norm': '5.542', 'learning_rate': '2.511e-05', 'epoch': '1.495'}                                                                                                                
{'loss': '0.2117', 'grad_norm': '4.16', 'learning_rate': '2.495e-05', 'epoch': '1.505'}                                                                                                                 
{'loss': '0.1773', 'grad_norm': '5.374', 'learning_rate': '2.479e-05', 'epoch': '1.514'}                                                                                                                
{'loss': '0.2424', 'grad_norm': '4.46', 'learning_rate': '2.463e-05', 'epoch': '1.524'}
{'loss': '0.1982', 'grad_norm': '4.303', 'learning_rate': '2.448e-05', 'epoch': '1.533'}                                                                                                                
{'loss': '0.2701', 'grad_norm': '4.167', 'learning_rate': '2.432e-05', 'epoch': '1.543'}                                                                                                                
{'loss': '0.1701', 'grad_norm': '3.464', 'learning_rate': '2.416e-05', 'epoch': '1.552'}                                                                                                                
{'loss': '0.1835', 'grad_norm': '4.997', 'learning_rate': '2.4e-05', 'epoch': '1.562'}                                                                                                                  
{'loss': '0.1971', 'grad_norm': '5.061', 'learning_rate': '2.384e-05', 'epoch': '1.571'}                                                                                                                
{'loss': '0.213', 'grad_norm': '3.762', 'learning_rate': '2.368e-05', 'epoch': '1.581'}                                                                                                                 
{'loss': '0.1879', 'grad_norm': '5.157', 'learning_rate': '2.352e-05', 'epoch': '1.59'}                                                                                                                 
{'loss': '0.2315', 'grad_norm': '6.06', 'learning_rate': '2.337e-05', 'epoch': '1.6'}                                                                                                                   
{'loss': '0.2437', 'grad_norm': '3.621', 'learning_rate': '2.321e-05', 'epoch': '1.61'}                                                                                                                 
{'loss': '0.1308', 'grad_norm': '4.012', 'learning_rate': '2.305e-05', 'epoch': '1.619'}                                                                                                                
{'loss': '0.1618', 'grad_norm': '4.128', 'learning_rate': '2.289e-05', 'epoch': '1.629'}                                                                                                                
{'loss': '0.2125', 'grad_norm': '5.182', 'learning_rate': '2.273e-05', 'epoch': '1.638'}                                                                                                                
{'loss': '0.1869', 'grad_norm': '4.784', 'learning_rate': '2.257e-05', 'epoch': '1.648'}                                                                                                                
{'loss': '0.1648', 'grad_norm': '4.002', 'learning_rate': '2.241e-05', 'epoch': '1.657'}                                                                                                                
{'loss': '0.2235', 'grad_norm': '4.368', 'learning_rate': '2.225e-05', 'epoch': '1.667'}                                                                                                                
{'loss': '0.1646', 'grad_norm': '5.752', 'learning_rate': '2.21e-05', 'epoch': '1.676'}                                                                                                                 
{'loss': '0.1847', 'grad_norm': '5.057', 'learning_rate': '2.194e-05', 'epoch': '1.686'}                                                                                                                
{'loss': '0.1988', 'grad_norm': '4.061', 'learning_rate': '2.178e-05', 'epoch': '1.695'}                                                                                                                
{'loss': '0.1588', 'grad_norm': '4.545', 'learning_rate': '2.162e-05', 'epoch': '1.705'}                                                                                                                
{'loss': '0.1845', 'grad_norm': '5.061', 'learning_rate': '2.146e-05', 'epoch': '1.714'}
{'loss': '0.1684', 'grad_norm': '2.93', 'learning_rate': '2.13e-05', 'epoch': '1.724'}                                                                                                                  
{'loss': '0.1937', 'grad_norm': '5.402', 'learning_rate': '2.114e-05', 'epoch': '1.733'}                                                                                                                
{'loss': '0.1579', 'grad_norm': '5.771', 'learning_rate': '2.098e-05', 'epoch': '1.743'}                                                                                                                
{'loss': '0.2632', 'grad_norm': '4.462', 'learning_rate': '2.083e-05', 'epoch': '1.752'}                                                                                                                
{'loss': '0.1834', 'grad_norm': '4.801', 'learning_rate': '2.067e-05', 'epoch': '1.762'}                                                                                                                
{'loss': '0.1954', 'grad_norm': '5.151', 'learning_rate': '2.051e-05', 'epoch': '1.771'}                                                                                                                
{'loss': '0.1961', 'grad_norm': '4.755', 'learning_rate': '2.035e-05', 'epoch': '1.781'}                                                                                                                
{'loss': '0.19', 'grad_norm': '4.862', 'learning_rate': '2.019e-05', 'epoch': '1.79'}                                                                                                                   
{'loss': '0.1982', 'grad_norm': '5.285', 'learning_rate': '2.003e-05', 'epoch': '1.8'}                                                                                                                  
{'loss': '0.2258', 'grad_norm': '6.727', 'learning_rate': '1.987e-05', 'epoch': '1.81'}                                                                                                                 
{'loss': '0.2007', 'grad_norm': '3.898', 'learning_rate': '1.971e-05', 'epoch': '1.819'}                                                                                                                
{'loss': '0.2134', 'grad_norm': '6.191', 'learning_rate': '1.956e-05', 'epoch': '1.829'}                                                                                                                
{'loss': '0.1949', 'grad_norm': '4.654', 'learning_rate': '1.94e-05', 'epoch': '1.838'}                                                                                                                 
{'loss': '0.2045', 'grad_norm': '6.316', 'learning_rate': '1.924e-05', 'epoch': '1.848'}                                                                                                                
{'loss': '0.2482', 'grad_norm': '7.219', 'learning_rate': '1.908e-05', 'epoch': '1.857'}                                                                                                                
{'loss': '0.2076', 'grad_norm': '4.811', 'learning_rate': '1.892e-05', 'epoch': '1.867'}                                                                                                                
{'loss': '0.2401', 'grad_norm': '3.708', 'learning_rate': '1.876e-05', 'epoch': '1.876'}                                                                                                                
{'loss': '0.1723', 'grad_norm': '4.611', 'learning_rate': '1.86e-05', 'epoch': '1.886'}                                                                                                                 
{'loss': '0.2041', 'grad_norm': '4.735', 'learning_rate': '1.844e-05', 'epoch': '1.895'}                                                                                                                
{'loss': '0.1792', 'grad_norm': '3.953', 'learning_rate': '1.829e-05', 'epoch': '1.905'}
{'loss': '0.1503', 'grad_norm': '5.115', 'learning_rate': '1.813e-05', 'epoch': '1.914'}                                                                                                                
{'loss': '0.2672', 'grad_norm': '7.093', 'learning_rate': '1.797e-05', 'epoch': '1.924'}                                                                                                                
{'loss': '0.2029', 'grad_norm': '3.542', 'learning_rate': '1.781e-05', 'epoch': '1.933'}                                                                                                                
{'loss': '0.2193', 'grad_norm': '4.07', 'learning_rate': '1.765e-05', 'epoch': '1.943'}                                                                                                                 
{'loss': '0.1979', 'grad_norm': '5.414', 'learning_rate': '1.749e-05', 'epoch': '1.952'}                                                                                                                
{'loss': '0.1996', 'grad_norm': '4.696', 'learning_rate': '1.733e-05', 'epoch': '1.962'}                                                                                                                
{'loss': '0.151', 'grad_norm': '3.29', 'learning_rate': '1.717e-05', 'epoch': '1.971'}                                                                                                                  
{'loss': '0.2443', 'grad_norm': '4.577', 'learning_rate': '1.702e-05', 'epoch': '1.981'}                                                                                                                
{'loss': '0.1629', 'grad_norm': '6.434', 'learning_rate': '1.686e-05', 'epoch': '1.99'}                                                                                                                 
{'loss': '0.2278', 'grad_norm': '5.347', 'learning_rate': '1.67e-05', 'epoch': '2'}                                                                                                                     
{'loss': '0.1999', 'grad_norm': '5.506', 'learning_rate': '1.654e-05', 'epoch': '2.01'}                                                                                                                 
{'loss': '0.1959', 'grad_norm': '6.054', 'learning_rate': '1.638e-05', 'epoch': '2.019'}                                                                                                                
{'loss': '0.1669', 'grad_norm': '3.878', 'learning_rate': '1.622e-05', 'epoch': '2.029'}                                                                                                                
{'loss': '0.1711', 'grad_norm': '4.967', 'learning_rate': '1.606e-05', 'epoch': '2.038'}                                                                                                                
{'loss': '0.2011', 'grad_norm': '4.523', 'learning_rate': '1.59e-05', 'epoch': '2.048'}                                                                                                                 
{'loss': '0.2542', 'grad_norm': '6.711', 'learning_rate': '1.575e-05', 'epoch': '2.057'}                                                                                                                
{'loss': '0.1736', 'grad_norm': '4.922', 'learning_rate': '1.559e-05', 'epoch': '2.067'}                                                                                                                
{'loss': '0.2268', 'grad_norm': '4.771', 'learning_rate': '1.543e-05', 'epoch': '2.076'}                                                                                                                
{'loss': '0.1765', 'grad_norm': '3.451', 'learning_rate': '1.527e-05', 'epoch': '2.086'}                                                                                                                
{'loss': '0.2447', 'grad_norm': '7.507', 'learning_rate': '1.511e-05', 'epoch': '2.095'}
{'loss': '0.2067', 'grad_norm': '7.176', 'learning_rate': '1.495e-05', 'epoch': '2.105'}                                                                                                                
{'loss': '0.1625', 'grad_norm': '3.636', 'learning_rate': '1.479e-05', 'epoch': '2.114'}                                                                                                                
{'loss': '0.2137', 'grad_norm': '4.426', 'learning_rate': '1.463e-05', 'epoch': '2.124'}                                                                                                                
{'loss': '0.1937', 'grad_norm': '5.283', 'learning_rate': '1.448e-05', 'epoch': '2.133'}                                                                                                                
{'loss': '0.1854', 'grad_norm': '4.985', 'learning_rate': '1.432e-05', 'epoch': '2.143'}                                                                                                                
{'loss': '0.1739', 'grad_norm': '6.78', 'learning_rate': '1.416e-05', 'epoch': '2.152'}                                                                                                                 
{'loss': '0.1856', 'grad_norm': '4.508', 'learning_rate': '1.4e-05', 'epoch': '2.162'}                                                                                                                  
{'loss': '0.1935', 'grad_norm': '5.95', 'learning_rate': '1.384e-05', 'epoch': '2.171'}                                                                                                                 
{'loss': '0.2124', 'grad_norm': '4.165', 'learning_rate': '1.368e-05', 'epoch': '2.181'}                                                                                                                
{'loss': '0.1677', 'grad_norm': '4.18', 'learning_rate': '1.352e-05', 'epoch': '2.19'}                                                                                                                  
{'loss': '0.1924', 'grad_norm': '5.22', 'learning_rate': '1.337e-05', 'epoch': '2.2'}                                                                                                                   
{'loss': '0.2012', 'grad_norm': '5.157', 'learning_rate': '1.321e-05', 'epoch': '2.21'}                                                                                                                 
{'loss': '0.1809', 'grad_norm': '5.075', 'learning_rate': '1.305e-05', 'epoch': '2.219'}                                                                                                                
{'loss': '0.2256', 'grad_norm': '5.201', 'learning_rate': '1.289e-05', 'epoch': '2.229'}                                                                                                                
{'loss': '0.1548', 'grad_norm': '5.008', 'learning_rate': '1.273e-05', 'epoch': '2.238'}                                                                                                                
{'loss': '0.1894', 'grad_norm': '6.04', 'learning_rate': '1.257e-05', 'epoch': '2.248'}                                                                                                                 
{'loss': '0.2219', 'grad_norm': '6.534', 'learning_rate': '1.241e-05', 'epoch': '2.257'}                                                                                                                
{'loss': '0.2997', 'grad_norm': '4.86', 'learning_rate': '1.225e-05', 'epoch': '2.267'}                                                                                                                 
{'loss': '0.1423', 'grad_norm': '3.824', 'learning_rate': '1.21e-05', 'epoch': '2.276'}                                                                                                                 
{'loss': '0.2179', 'grad_norm': '5.4', 'learning_rate': '1.194e-05', 'epoch': '2.286'}
{'loss': '0.1853', 'grad_norm': '4.937', 'learning_rate': '1.178e-05', 'epoch': '2.295'}                                                                                                                
{'loss': '0.1729', 'grad_norm': '3.06', 'learning_rate': '1.162e-05', 'epoch': '2.305'}                                                                                                                 
{'loss': '0.1901', 'grad_norm': '5.886', 'learning_rate': '1.146e-05', 'epoch': '2.314'}                                                                                                                
{'loss': '0.2414', 'grad_norm': '5.905', 'learning_rate': '1.13e-05', 'epoch': '2.324'}                                                                                                                 
{'loss': '0.2091', 'grad_norm': '4.524', 'learning_rate': '1.114e-05', 'epoch': '2.333'}                                                                                                                
{'loss': '0.1719', 'grad_norm': '6.092', 'learning_rate': '1.098e-05', 'epoch': '2.343'}                                                                                                                
{'loss': '0.1607', 'grad_norm': '5.394', 'learning_rate': '1.083e-05', 'epoch': '2.352'}                                                                                                                
{'loss': '0.214', 'grad_norm': '4.28', 'learning_rate': '1.067e-05', 'epoch': '2.362'}                                                                                                                  
{'loss': '0.2235', 'grad_norm': '6.801', 'learning_rate': '1.051e-05', 'epoch': '2.371'}                                                                                                                
{'loss': '0.1486', 'grad_norm': '4.048', 'learning_rate': '1.035e-05', 'epoch': '2.381'}                                                                                                                
{'loss': '0.155', 'grad_norm': '4.514', 'learning_rate': '1.019e-05', 'epoch': '2.39'}                                                                                                                  
{'loss': '0.208', 'grad_norm': '4.762', 'learning_rate': '1.003e-05', 'epoch': '2.4'}                                                                                                                   
{'loss': '0.1765', 'grad_norm': '7.535', 'learning_rate': '9.873e-06', 'epoch': '2.41'}                                                                                                                 
{'loss': '0.3509', 'grad_norm': '7.282', 'learning_rate': '9.714e-06', 'epoch': '2.419'}                                                                                                                
{'loss': '0.2156', 'grad_norm': '7.201', 'learning_rate': '9.556e-06', 'epoch': '2.429'}                                                                                                                
{'loss': '0.1493', 'grad_norm': '4.581', 'learning_rate': '9.397e-06', 'epoch': '2.438'}                                                                                                                
{'loss': '0.1911', 'grad_norm': '4.495', 'learning_rate': '9.238e-06', 'epoch': '2.448'}                                                                                                                
{'loss': '0.2331', 'grad_norm': '6.663', 'learning_rate': '9.079e-06', 'epoch': '2.457'}                                                                                                                
{'loss': '0.1955', 'grad_norm': '4.414', 'learning_rate': '8.921e-06', 'epoch': '2.467'}                                                                                                                
{'loss': '0.1705', 'grad_norm': '6.15', 'learning_rate': '8.762e-06', 'epoch': '2.476'}
{'loss': '0.17', 'grad_norm': '4.908', 'learning_rate': '8.603e-06', 'epoch': '2.486'}                                                                                                                  
{'loss': '0.1699', 'grad_norm': '4.479', 'learning_rate': '8.444e-06', 'epoch': '2.495'}                                                                                                                
{'loss': '0.1743', 'grad_norm': '5.607', 'learning_rate': '8.286e-06', 'epoch': '2.505'}                                                                                                                
{'loss': '0.2613', 'grad_norm': '4.585', 'learning_rate': '8.127e-06', 'epoch': '2.514'}                                                                                                                
{'loss': '0.1897', 'grad_norm': '4.2', 'learning_rate': '7.968e-06', 'epoch': '2.524'}                                                                                                                  
{'loss': '0.215', 'grad_norm': '4.003', 'learning_rate': '7.81e-06', 'epoch': '2.533'}                                                                                                                  
{'loss': '0.1936', 'grad_norm': '4.852', 'learning_rate': '7.651e-06', 'epoch': '2.543'}                                                                                                                
{'loss': '0.169', 'grad_norm': '5.788', 'learning_rate': '7.492e-06', 'epoch': '2.552'}                                                                                                                 
{'loss': '0.1584', 'grad_norm': '3.775', 'learning_rate': '7.333e-06', 'epoch': '2.562'}                                                                                                                
{'loss': '0.1503', 'grad_norm': '4.373', 'learning_rate': '7.175e-06', 'epoch': '2.571'}                                                                                                                
{'loss': '0.1383', 'grad_norm': '3.116', 'learning_rate': '7.016e-06', 'epoch': '2.581'}                                                                                                                
{'loss': '0.1794', 'grad_norm': '3.642', 'learning_rate': '6.857e-06', 'epoch': '2.59'}                                                                                                                 
{'loss': '0.1906', 'grad_norm': '7.363', 'learning_rate': '6.698e-06', 'epoch': '2.6'}                                                                                                                  
{'loss': '0.1935', 'grad_norm': '4.898', 'learning_rate': '6.54e-06', 'epoch': '2.61'}                                                                                                                  
{'loss': '0.1838', 'grad_norm': '4.895', 'learning_rate': '6.381e-06', 'epoch': '2.619'}                                                                                                                
{'loss': '0.1485', 'grad_norm': '4.271', 'learning_rate': '6.222e-06', 'epoch': '2.629'}                                                                                                                
{'loss': '0.1846', 'grad_norm': '5.264', 'learning_rate': '6.063e-06', 'epoch': '2.638'}                                                                                                                
{'loss': '0.222', 'grad_norm': '3.988', 'learning_rate': '5.905e-06', 'epoch': '2.648'}                                                                                                                 
{'loss': '0.2489', 'grad_norm': '6.139', 'learning_rate': '5.746e-06', 'epoch': '2.657'}                                                                                                                
{'loss': '0.191', 'grad_norm': '6.314', 'learning_rate': '5.587e-06', 'epoch': '2.667'} 
{'loss': '0.1941', 'grad_norm': '4.014', 'learning_rate': '5.429e-06', 'epoch': '2.676'}                                                                                                                
{'loss': '0.1709', 'grad_norm': '3.939', 'learning_rate': '5.27e-06', 'epoch': '2.686'}                                                                                                                 
{'loss': '0.2278', 'grad_norm': '3.996', 'learning_rate': '5.111e-06', 'epoch': '2.695'}                                                                                                                
{'loss': '0.1497', 'grad_norm': '3.78', 'learning_rate': '4.952e-06', 'epoch': '2.705'}                                                                                                                 
{'loss': '0.1917', 'grad_norm': '4.705', 'learning_rate': '4.794e-06', 'epoch': '2.714'}                                                                                                                
{'loss': '0.1826', 'grad_norm': '4.925', 'learning_rate': '4.635e-06', 'epoch': '2.724'}                                                                                                                
{'loss': '0.2401', 'grad_norm': '5.755', 'learning_rate': '4.476e-06', 'epoch': '2.733'}                                                                                                                
{'loss': '0.1536', 'grad_norm': '3.272', 'learning_rate': '4.317e-06', 'epoch': '2.743'}                                                                                                                
{'loss': '0.2041', 'grad_norm': '5.887', 'learning_rate': '4.159e-06', 'epoch': '2.752'}                                                                                                                
{'loss': '0.1862', 'grad_norm': '4.952', 'learning_rate': '4e-06', 'epoch': '2.762'}                                                                                                                    
{'loss': '0.1895', 'grad_norm': '5.817', 'learning_rate': '3.841e-06', 'epoch': '2.771'}                                                                                                                
{'loss': '0.1825', 'grad_norm': '4.55', 'learning_rate': '3.683e-06', 'epoch': '2.781'}                                                                                                                 
{'loss': '0.231', 'grad_norm': '6.13', 'learning_rate': '3.524e-06', 'epoch': '2.79'}                                                                                                                   
{'loss': '0.1627', 'grad_norm': '3.907', 'learning_rate': '3.365e-06', 'epoch': '2.8'}                                                                                                                  
{'loss': '0.1943', 'grad_norm': '6.811', 'learning_rate': '3.206e-06', 'epoch': '2.81'}                                                                                                                 
{'loss': '0.165', 'grad_norm': '4.925', 'learning_rate': '3.048e-06', 'epoch': '2.819'}                                                                                                                 
{'loss': '0.1917', 'grad_norm': '9.019', 'learning_rate': '2.889e-06', 'epoch': '2.829'}                                                                                                                
{'loss': '0.1752', 'grad_norm': '6.442', 'learning_rate': '2.73e-06', 'epoch': '2.838'}                                                                                                                 
{'loss': '0.2135', 'grad_norm': '5.082', 'learning_rate': '2.571e-06', 'epoch': '2.848'}                                                                                                                
{'loss': '0.1671', 'grad_norm': '4.348', 'learning_rate': '2.413e-06', 'epoch': '2.857'} 
{'loss': '0.2096', 'grad_norm': '6.547', 'learning_rate': '2.254e-06', 'epoch': '2.867'}                                                                                                                
{'loss': '0.2065', 'grad_norm': '5.523', 'learning_rate': '2.095e-06', 'epoch': '2.876'}                                                                                                                
{'loss': '0.174', 'grad_norm': '5.326', 'learning_rate': '1.937e-06', 'epoch': '2.886'}                                                                                                                 
{'loss': '0.2088', 'grad_norm': '5.126', 'learning_rate': '1.778e-06', 'epoch': '2.895'}                                                                                                                
{'loss': '0.1507', 'grad_norm': '5.459', 'learning_rate': '1.619e-06', 'epoch': '2.905'}                                                                                                                
{'loss': '0.2153', 'grad_norm': '5.531', 'learning_rate': '1.46e-06', 'epoch': '2.914'}                                                                                                                 
{'loss': '0.1627', 'grad_norm': '5.914', 'learning_rate': '1.302e-06', 'epoch': '2.924'}                                                                                                                
{'loss': '0.218', 'grad_norm': '7.513', 'learning_rate': '1.143e-06', 'epoch': '2.933'}                                                                                                                 
{'loss': '0.1641', 'grad_norm': '5.662', 'learning_rate': '9.841e-07', 'epoch': '2.943'}                                                                                                                
{'loss': '0.2389', 'grad_norm': '5.178', 'learning_rate': '8.254e-07', 'epoch': '2.952'}                                                                                                                
{'loss': '0.1781', 'grad_norm': '5.907', 'learning_rate': '6.667e-07', 'epoch': '2.962'}                                                                                                                
{'loss': '0.2004', 'grad_norm': '5.575', 'learning_rate': '5.079e-07', 'epoch': '2.971'}                                                                                                                
{'loss': '0.1718', 'grad_norm': '6.841', 'learning_rate': '3.492e-07', 'epoch': '2.981'}                                                                                                                
{'loss': '0.1534', 'grad_norm': '4.139', 'learning_rate': '1.905e-07', 'epoch': '2.99'}                                                                                                                 
{'loss': '0.1765', 'grad_norm': '5.485', 'learning_rate': '3.175e-08', 'epoch': '3'}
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

