verbose off
cluster surface off
cluster reference-point l(A) 0 0 0
add cluster atom O l(A) 0.00000000 0.00000000 0.00000000
add cluster atom Mg l(A) 0.00000000 0.00000000 2.10600000
add cluster atom O l(A) -2.10600000 0.00000000 2.10600000
add cluster atom O l(A) 0.00000000 -2.10600000 2.10600000
add cluster atom O l(A) 0.00000000 2.10600000 2.10600000
add cluster atom O l(A) 2.10600000 0.00000000 2.10600000
add cluster atom Mg l(A) -2.10600000 -2.10600000 2.10600000
add cluster atom Mg l(A) -2.10600000 2.10600000 2.10600000
add cluster atom Mg l(A) 2.10600000 -2.10600000 2.10600000
add cluster atom Mg l(A) 2.10600000 2.10600000 2.10600000
add cluster atom Mg l(A) -2.10600000 0.00000000 0.00000000
add cluster atom Mg l(A) 0.00000000 -2.10600000 0.00000000
add cluster atom Mg l(A) 0.00000000 2.10600000 0.00000000
add cluster atom Mg l(A) 2.10600000 0.00000000 0.00000000
add cluster atom O l(A) -2.10600000 -2.10600000 0.00000000
add cluster atom O l(A) -2.10600000 2.10600000 0.00000000
add cluster atom O l(A) 2.10600000 -2.10600000 0.00000000
add cluster atom O l(A) 2.10600000 2.10600000 0.00000000
add cluster atom Mg l(A) 0.00000000 0.00000000 -2.10600000
add cluster atom O l(A) -2.10600000 0.00000000 -2.10600000
add cluster atom O l(A) 0.00000000 -2.10600000 -2.10600000
add cluster atom O l(A) 0.00000000 2.10600000 -2.10600000
add cluster atom O l(A) 2.10600000 0.00000000 -2.10600000
add cluster atom Mg l(A) -2.10600000 -2.10600000 -2.10600000
add cluster atom Mg l(A) -2.10600000 2.10600000 -2.10600000
add cluster atom Mg l(A) 2.10600000 -2.10600000 -2.10600000
add cluster atom Mg l(A) 2.10600000 2.10600000 -2.10600000
emitters 1 l(A)
  0.00000000 0.00000000 0.00000000 8
cluster surface l(A) 2.10600000
initial state 1s
V0 E(eV) 11.000000
lmax 10
temperature 0.00 750.00
imfp inline 1 l(A) 8.308295
scatterer 12 scat_Mg.dat
scatterer 12 mass Mg
scatterer 8 scat_O.dat
scatterer 8 mass O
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
