cmake_minimum_required(VERSION 3.20)
project(luna_lite VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# -----------------------------------------------------------------------------
# De propósito, NENHUMA flag de -march é forçada aqui. A versão anterior
# deste projeto ligava "-march=armv8.2-a+dotprod" pra qualquer build
# aarch64, assumindo que todo chip ARM64 tem a extensão dotprod — o que não
# é verdade (alguns SoCs de entrada/meio-termo não têm), e causava SIGILL
# silencioso em hardware sem essa extensão.
#
# Aqui, o código de aceleração que precisa de dotprod (src/sdot.cpp) usa
# atributos de "target" por função, então compila em QUALQUER build aarch64
# sem precisar do -march global, e decide em TEMPO DE EXECUÇÃO (lendo a
# capability real do chip) se usa ou não. Resultado: um binário só, sem
# flags especiais, funciona em qualquer PC e qualquer Android.
#
# LUNA_NATIVE é opcional, pra quem quer espremer desempenho na MESMA
# máquina onde vai compilar E rodar (não dá pra distribuir o binário pra
# outro aparelho depois, pode usar instrução que o outro não tem).
# -----------------------------------------------------------------------------
option(LUNA_NATIVE "Compilar com -march=native (só pra uso na mesma máquina)" OFF)

if(MSVC)
  set(CMAKE_CXX_FLAGS_RELEASE "/O2")
else()
  set(CMAKE_CXX_FLAGS_RELEASE "-O3 -funroll-loops")
  if(LUNA_NATIVE)
    add_compile_options(-march=native)
  endif()
endif()

file(GLOB_RECURSE LUNA_CORE_SRC
  src/*.cpp
  src/backends/*/*.cpp
)
list(REMOVE_ITEM LUNA_CORE_SRC ${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp)

add_library(luna_core STATIC ${LUNA_CORE_SRC})
target_include_directories(luna_core PUBLIC include)

find_package(Threads REQUIRED)
target_link_libraries(luna_core PUBLIC Threads::Threads)

add_executable(luna src/main.cpp)
target_link_libraries(luna PRIVATE luna_core)

if(WIN32)
  target_link_libraries(luna_core PUBLIC ws2_32)
endif()

install(TARGETS luna RUNTIME DESTINATION bin)

# Testes unitários (sem modelo, sem rede):
#   cmake -B build -DLUNA_BUILD_TESTS=ON && cmake --build build -j && ./build/luna_testes
option(LUNA_BUILD_TESTS "Compilar os testes unitarios (tests/teste_unidade.cpp)" OFF)
if(LUNA_BUILD_TESTS)
  add_executable(luna_testes tests/teste_unidade.cpp)
  target_link_libraries(luna_testes PRIVATE luna_core)
endif()
