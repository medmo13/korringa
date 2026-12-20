verbose off
cluster surface off
cluster reference-point l(A) 0 0 0
add cluster atom W l(A) 0.00000000 0.00000000 0.00000000
add cluster atom W l(A) -1.11899648 -1.11899648 2.23799296
add cluster atom W l(A) 1.11899648 1.11899648 2.23799296
add cluster atom W l(A) -1.58250000 1.58250000 2.23799296
add cluster atom W l(A) 1.58250000 -1.58250000 2.23799296
add cluster atom W l(A) -2.70149648 0.46350352 0.00000000
add cluster atom W l(A) -0.46350352 2.70149648 0.00000000
add cluster atom W l(A) 0.46350352 -2.70149648 0.00000000
add cluster atom W l(A) 2.70149648 -0.46350352 0.00000000
add cluster atom W l(A) -2.23799296 -2.23799296 0.00000000
add cluster atom W l(A) 2.23799296 2.23799296 0.00000000
add cluster atom W l(A) -1.11899648 -1.11899648 -2.23799296
add cluster atom W l(A) 1.11899648 1.11899648 -2.23799296
add cluster atom W l(A) -1.58250000 1.58250000 -2.23799296
add cluster atom W l(A) 1.58250000 -1.58250000 -2.23799296
emitters 1 l(A)
  0.00000000 0.00000000 0.00000000 74
cluster surface l(A) 2.23800000
initial state 4f
V0 E(eV) 12.000000
lmax 10
temperature 0.00 400.00
imfp inline 1 l(A) 5.116956
scatterer 74 scat_W.dat
scatterer 74 mass W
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
