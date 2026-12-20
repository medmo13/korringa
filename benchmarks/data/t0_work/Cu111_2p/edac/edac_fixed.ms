verbose off
cluster surface off
cluster reference-point l(A) 0 0 0
add cluster atom Cu l(A) 0.00000000 0.00000000 0.00000000
add cluster atom Cu l(A) -1.42553031 0.38196969 2.08712122
add cluster atom Cu l(A) 0.38196969 -1.42553031 2.08712122
add cluster atom Cu l(A) 1.04356061 1.04356061 2.08712122
add cluster atom Cu l(A) -2.46909092 -0.66159092 0.00000000
add cluster atom Cu l(A) -1.80750000 1.80750000 0.00000000
add cluster atom Cu l(A) -0.66159092 -2.46909092 0.00000000
add cluster atom Cu l(A) 0.66159092 2.46909092 0.00000000
add cluster atom Cu l(A) 1.80750000 -1.80750000 0.00000000
add cluster atom Cu l(A) 2.46909092 0.66159092 0.00000000
add cluster atom Cu l(A) -1.04356061 -1.04356061 -2.08712122
add cluster atom Cu l(A) -0.38196969 1.42553031 -2.08712122
add cluster atom Cu l(A) 1.42553031 -0.38196969 -2.08712122
emitters 1 l(A)
  0.00000000 0.00000000 0.00000000 29
cluster surface l(A) 2.08712122
initial state 2p
V0 E(eV) 10.500000
lmax 10
temperature 0.00 343.00
imfp inline 1 l(A) 5.109222
scatterer 29 scat_Cu.dat
scatterer 29 mass Cu
rmat rmat_tier1.dat
emission energy E(eV) 150.0000 150.0000 1
emission angle theta 0.0000 80.0000 81
emission angle phi 0.0000 0.0000 1
iteration exact
orders 1 1
emission angle window 0
fixed cluster
polarization direction 0.0000 0.0000
scan pd edac_fixed.out
end
