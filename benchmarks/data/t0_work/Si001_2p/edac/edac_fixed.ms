verbose off
cluster surface off
cluster reference-point l(A) 0 0 0
add cluster atom Si l(A) 0.00000000 0.00000000 0.00000000
add cluster atom Si l(A) -1.35775000 1.35775000 1.35775000
add cluster atom Si l(A) 1.35775000 -1.35775000 1.35775000
add cluster atom Si l(A) -2.71550000 -2.71550000 0.00000000
add cluster atom Si l(A) -2.71550000 2.71550000 0.00000000
add cluster atom Si l(A) 2.71550000 -2.71550000 0.00000000
add cluster atom Si l(A) 2.71550000 2.71550000 0.00000000
add cluster atom Si l(A) -1.35775000 -1.35775000 -1.35775000
add cluster atom Si l(A) 1.35775000 1.35775000 -1.35775000
add cluster atom Si l(A) -2.71550000 0.00000000 -2.71550000
add cluster atom Si l(A) 0.00000000 -2.71550000 -2.71550000
add cluster atom Si l(A) 0.00000000 2.71550000 -2.71550000
add cluster atom Si l(A) 2.71550000 0.00000000 -2.71550000
emitters 1 l(A)
  0.00000000 0.00000000 0.00000000 14
cluster surface l(A) 1.35800000
initial state 2p
V0 E(eV) 10.000000
lmax 10
temperature 0.00 645.00
imfp inline 1 l(A) 5.496537
scatterer 14 scat_Si.dat
scatterer 14 mass Si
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
