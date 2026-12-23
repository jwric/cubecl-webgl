//! Small kernels whose results are compared with plain Rust.

use cubecl_core::{self as cubecl, prelude::*, server::Handle};
use cubecl_server::runtime::Runtime;

use crate::WebGlRuntime;

fn client() -> Client {
    WebGlRuntime::client(&Default::default())
}

fn buffer(client: &Client, values: &[u32]) -> Handle {
    client.create_from_slice(u32::as_bytes(values))
}

fn argument(handle: &Handle, length: usize) -> BufferArg {
    // SAFETY: every test passes at most the number of elements that its buffer holds.
    unsafe { BufferArg::from_raw_parts(handle.clone(), length) }
}

fn values(client: &Client, handle: Handle) -> Vec<u32> {
    let bytes = client
        .read_one(handle)
        .expect("the buffer should be written");
    u32::from_bytes(&bytes).to_vec()
}

/// Returns the error from reading `handle`.
fn refusal(client: &Client, handle: Handle) -> String {
    let error = client
        .read_one(handle)
        .expect_err("the launch should be refused");
    format!("{error}")
}

fn line(unit_count: usize) -> (CubeCount, CubeDim) {
    let cubes = unit_count.div_ceil(4) as u32;
    (CubeCount::Static(cubes, 1, 1), CubeDim::new_1d(4))
}

const LENGTHS: [usize; 8] = [1, 3, 4, 17, 64, 2048 * 4 + 5, 50_000, 100_001];

#[cube(launch)]
fn double(input: &[u32], output: &mut [u32]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS] * 2 + 1;
    }
}

#[test]
fn a_map_writes_every_element() {
    let client = client();
    for length in LENGTHS {
        let numbers: Vec<u32> = (0..length as u32).map(|index| index * 7).collect();
        let input = buffer(&client, &numbers);
        let output = client.empty(length * 4);
        let (count, dim) = line(length);
        double::launch(
            &client,
            count,
            dim,
            argument(&input, length),
            argument(&output, length),
        );
        let expected: Vec<u32> = numbers.iter().map(|number| number * 2 + 1).collect();
        assert_eq!(values(&client, output), expected, "{length} elements");
    }
}

#[cube(launch)]
fn increase(data: &mut [u32], by: u32) {
    if ABSOLUTE_POS < data.len() {
        data[ABSOLUTE_POS] += by;
    }
}

#[test]
fn a_kernel_in_place_reads_what_it_replaces() {
    let client = client();
    for length in LENGTHS {
        let data = buffer(&client, &vec![5; length]);
        let (count, dim) = line(length);
        for by in 1..4 {
            increase::launch(&client, count.clone(), dim, argument(&data, length), by);
        }
        assert_eq!(values(&client, data), vec![11; length], "{length} elements");
    }
}

#[test]
fn words_beside_a_slice_survive() {
    let client = client();
    for (start, length) in [(4, 1), (4, 3), (8, 10), (4, 4), (0, 21), (4, 8190)] {
        let whole: Vec<u32> = (0..9000).collect();
        let data = buffer(&client, &whole);
        let after = whole.len() - start - length;
        let slice = data
            .clone()
            .offset_start(start as u64 * 4)
            .offset_end(after as u64 * 4);
        let (count, dim) = line(length);
        let input = buffer(&client, &vec![1; length]);
        double::launch(
            &client,
            count.clone(),
            dim,
            argument(&input, length),
            argument(&slice, length),
        );
        increase::launch(&client, count, dim, argument(&slice, length), 10);
        let mut expected = whole;
        expected[start..start + length].fill(13);
        assert_eq!(
            values(&client, data),
            expected,
            "{length} elements at {start}"
        );
    }
}

#[test]
fn a_slice_of_a_buffer_fills_another_of_it() {
    let client = client();
    let data = buffer(&client, &(0..64).collect::<Vec<_>>());
    let first = data.clone().offset_end(32 * 4);
    let second = data.clone().offset_start(32 * 4);
    let (count, dim) = line(32);
    double::launch(
        &client,
        count,
        dim,
        argument(&first, 32),
        argument(&second, 32),
    );
    let doubled = (0..32).map(|number| number * 2 + 1);
    let expected: Vec<u32> = (0..32).chain(doubled).collect();
    assert_eq!(values(&client, data), expected);
}

#[cube(launch)]
fn write_even(input: &[u32], output: &mut [u32]) {
    let value = input[ABSOLUTE_POS];
    if value & 1 == 0 {
        output[ABSOLUTE_POS] = value;
    }
}

#[test]
fn a_store_under_a_condition_keeps_the_others() {
    let client = client();
    let numbers: Vec<u32> = (0..1000).map(|index| index * index % 17).collect();
    let input = buffer(&client, &numbers);
    let output = buffer(&client, &[99; 1000]);
    let (count, dim) = line(1000);
    write_even::launch(
        &client,
        count,
        dim,
        argument(&input, 1000),
        argument(&output, 1000),
    );
    let kept = |number: &u32| {
        if number.is_multiple_of(2) {
            *number
        } else {
            99
        }
    };
    let expected: Vec<u32> = numbers.iter().map(kept).collect();
    assert_eq!(values(&client, output), expected);
}

#[cube(launch)]
fn permute(places: &[u32], output: &mut [u32]) {
    output[places[ABSOLUTE_POS] as usize] = ABSOLUTE_POS as u32;
}

#[test]
fn a_store_goes_where_the_device_says() {
    let client = client();
    for length in [4, 1024, 70_000] {
        // 7919 is coprime to every length, so each place is used once.
        let places: Vec<u32> = (0..length).map(|index| index * 7919 % length).collect();
        let (count, dim) = line(length as usize);
        let input = buffer(&client, &places);
        let output = client.empty(length as usize * 4);
        permute::launch(
            &client,
            count,
            dim,
            argument(&input, length as usize),
            argument(&output, length as usize),
        );
        let mut expected = vec![0; length as usize];
        for (unit, place) in places.iter().enumerate() {
            expected[*place as usize] = unit as u32;
        }
        assert_eq!(values(&client, output), expected, "{length} units");
    }
}

#[test]
fn the_last_unit_wins_a_word_and_the_rest_survive() {
    let client = client();
    let places: Vec<u32> = (0..64).map(|unit| unit / 8 * 3).collect();
    let input = buffer(&client, &places);
    let output = buffer(&client, &[77; 32]);
    let (count, dim) = line(64);
    permute::launch(
        &client,
        count,
        dim,
        argument(&input, 64),
        argument(&output, 32),
    );
    let mut expected = vec![77; 32];
    for (unit, place) in places.iter().enumerate() {
        expected[*place as usize] = unit as u32;
    }
    assert_eq!(values(&client, output), expected);
}

#[cube(launch)]
fn store_through_both(first: &mut [u32], second: &mut [u32]) {
    second[ABSOLUTE_POS] = 100 + ABSOLUTE_POS as u32;
    first[ABSOLUTE_POS] = 200 + ABSOLUTE_POS as u32;
}

#[test]
fn the_last_store_wins_a_word_two_bindings_hold() {
    let client = client();
    for start in [0, 4, 8] {
        let data = buffer(&client, &[7; 40]);
        let slice = |start: usize| {
            let handle = data.clone().offset_start(start as u64 * 4);
            argument(&handle.offset_end((24 - start as u64) * 4), 16)
        };
        let (count, dim) = line(16);
        store_through_both::launch(&client, count, dim, slice(0), slice(start));
        let mut expected = [7; 40];
        for unit in 0..16 {
            expected[start + unit] = 100 + unit as u32;
            expected[unit] = 200 + unit as u32;
        }
        assert_eq!(values(&client, data), expected, "{start} words apart");
    }
}

#[cube(launch)]
fn fan_out(output: &mut [u32], trips: u32) {
    for trip in 0..trips {
        output[ABSOLUTE_POS * trips as usize + trip as usize] = ABSOLUTE_POS as u32 * 1000 + trip;
    }
}

#[test]
fn a_loop_stores_as_often_as_a_scalar_says() {
    let client = client();
    for trips in [1, 2, 3, 5, 8, 40] {
        let length = 64 * trips as usize;
        let output = client.empty(length * 4);
        let (count, dim) = line(64);
        fan_out::launch(&client, count, dim, argument(&output, length), trips);
        let expected: Vec<u32> = (0..64)
            .flat_map(|unit| (0..trips).map(move |trip| unit * 1000 + trip))
            .collect();
        assert_eq!(values(&client, output), expected, "{trips} trips");
    }
}

#[cube(launch)]
fn six_outputs(
    a: &mut [u32],
    b: &mut [u32],
    c: &mut [u32],
    d: &mut [u32],
    e: &mut [u32],
    f: &mut [u32],
) {
    let unit = ABSOLUTE_POS as u32;
    a[ABSOLUTE_POS] = unit;
    b[ABSOLUTE_POS] = unit + 1;
    c[ABSOLUTE_POS] = unit + 2;
    d[ABSOLUTE_POS] = unit + 3;
    e[ABSOLUTE_POS] = unit + 4;
    f[ABSOLUTE_POS] = unit + 5;
}

#[test]
fn a_kernel_stores_to_more_buffers_than_a_pass_renders_to() {
    let client = client();
    let outputs: Vec<Handle> = (0..6).map(|_| client.empty(100 * 4)).collect();
    let (count, dim) = line(100);
    let [a, b, c, d, e, f] = [0, 1, 2, 3, 4, 5].map(|at: usize| argument(&outputs[at], 100));
    six_outputs::launch(&client, count, dim, a, b, c, d, e, f);
    for (offset, output) in (0..).zip(outputs) {
        let expected: Vec<u32> = (offset..100 + offset).collect();
        assert_eq!(values(&client, output), expected);
    }
}

#[cube(launch)]
fn builtins(output: &mut [u32]) {
    let first = ABSOLUTE_POS * 8;
    output[first] = UNIT_POS_X;
    output[first + 1] = UNIT_POS_Y;
    output[first + 2] = UNIT_POS_Z;
    output[first + 3] = CUBE_POS_X;
    output[first + 4] = CUBE_POS_Y;
    output[first + 5] = CUBE_POS_Z;
    output[first + 6] = UNIT_POS;
    output[first + 7] = CUBE_POS as u32;
}

#[test]
fn units_know_their_place_on_every_axis() {
    let client = client();
    let (dim, cubes) = ([2u32, 3, 4], [3u32, 2, 5]);
    let (cube_units, cube_count) = (24, 30);
    let length = (cube_units * cube_count * 8) as usize;
    let output = client.empty(length * 4);
    builtins::launch(
        &client,
        CubeCount::Static(cubes[0], cubes[1], cubes[2]),
        CubeDim::new_3d(dim[0], dim[1], dim[2]),
        argument(&output, length),
    );
    let place = |at: u32, sizes: [u32; 3]| {
        let row = at / sizes[0];
        [at % sizes[0], row % sizes[1], row / sizes[1]]
    };
    let units = (0..cube_count).flat_map(|cube| (0..cube_units).map(move |unit| (cube, unit)));
    let expected: Vec<u32> = units
        .flat_map(|(cube, unit)| {
            let [x, y, z] = place(unit, dim);
            let [cube_x, cube_y, cube_z] = place(cube, cubes);
            [x, y, z, cube_x, cube_y, cube_z, unit, cube]
        })
        .collect();
    assert_eq!(values(&client, output), expected);
}

#[cube(launch)]
fn halve_vectors<N: Size>(input: &[Vector<f32, N>], output: &mut [Vector<f32, N>]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS] * Vector::new(0.5);
    }
}

#[test]
fn vectors_of_every_width_are_stored_whole() {
    let client = client();
    for width in [1, 2, 4] {
        for vectors in [1, 3, 5, 5000] {
            let length = vectors * width;
            let numbers: Vec<f32> = (0..length).map(|index| index as f32).collect();
            let input = client.create_from_slice(f32::as_bytes(&numbers));
            let output = client.empty(length * 4);
            let (count, dim) = line(vectors);
            halve_vectors::launch(
                &client,
                count,
                dim,
                width,
                argument(&input, length),
                argument(&output, length),
            );
            let bytes = client
                .read_one(output)
                .expect("the buffer should be written");
            let expected: Vec<f32> = numbers.iter().map(|number| number * 0.5).collect();
            assert_eq!(f32::from_bytes(&bytes), expected, "{vectors} of {width}");
        }
    }
}

#[cube(launch)]
fn divide_each<I: Int, N: Size>(
    numbers: &[Vector<I, N>],
    divisors: &[Vector<I, N>],
    quotients: &mut [Vector<I, N>],
    rests: &mut [Vector<I, N>],
) {
    let [number, divisor] = [numbers[ABSOLUTE_POS], divisors[ABSOLUTE_POS]];
    quotients[ABSOLUTE_POS] = number / divisor;
    rests[ABSOLUTE_POS] = number % divisor;
}

#[cube(launch)]
fn divide_by_one(numbers: &[u32], quotients: &mut [u32], rests: &mut [u32], divisor: u32) {
    quotients[ABSOLUTE_POS] = numbers[ABSOLUTE_POS] / divisor;
    rests[ABSOLUTE_POS] = numbers[ABSOLUTE_POS] % divisor;
}

/// Returns `count` numbers with their divisors, of all magnitudes. Most numbers are close to a
/// multiple of their divisor, where a rounded quotient is wrong.
fn divisions(count: usize) -> Vec<(u32, u32)> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 32) as u32
    };
    let divisions = (0..count).map(|at| {
        let divisor = (next() >> (next() % 32)).max(1);
        let quotient = (next() >> (next() % 32)).min(u32::MAX / divisor);
        let multiple = quotient * divisor;
        let number = match at % 8 {
            0 => next(),
            1 => multiple,
            2 => multiple.wrapping_add(1),
            near => multiple.wrapping_sub(near as u32 - 2),
        };
        (number, divisor)
    });
    divisions.collect()
}

/// Describes the wrong results in `found`, the quotients and remainders of `divisions`. Returns
/// `None` if there are none. The message starts with `name`.
fn wrong_divisions<T: Copy + Into<i64>>(
    name: &str,
    divisions: &[(T, T)],
    found: [Vec<T>; 2],
) -> Option<String> {
    let [quotients, rests] = found;
    assert_eq!([quotients.len(), rests.len()], [divisions.len(); 2]);
    let wrong: Vec<_> = divisions
        .iter()
        .zip(quotients.iter().zip(&rests))
        .map(|((number, divisor), (quotient, rest))| {
            [*number, *divisor, *quotient, *rest].map(Into::<i64>::into)
        })
        .filter(|[number, divisor, quotient, rest]| {
            [*quotient, *rest] != [number / divisor, number % divisor]
        })
        .collect();
    let least = wrong.iter().min_by_key(|[number, ..]| number.abs())?;
    let off = |[number, divisor, quotient, _]: &[i64; 4]| quotient - number / divisor;
    let offs = wrong.iter().map(off);
    let largest_divisor = wrong.iter().map(|[_, divisor, ..]| divisor.abs()).max();
    Some(format!(
        "{name}: {} of {} are wrong, their quotients by {:?} to {:?}, with divisors up to \
         {largest_divisor:?}; of the least number, and its divisor, quotient and rest: {least:?}; first: {:?}",
        wrong.len(),
        divisions.len(),
        offs.clone().min(),
        offs.max(),
        &wrong[..wrong.len().min(3)]
    ))
}

#[test]
fn integers_divide_as_on_the_cpu() {
    const COUNT: usize = 1 << 16;
    let client = client();
    let unsigned = divisions(COUNT);
    let signed: Vec<(i32, i32)> = unsigned
        .iter()
        .map(|(number, divisor)| (*number as i32, *divisor as i32))
        .map(|(number, divisor)| (number.max(-i32::MAX), divisor))
        .collect();
    let mut wrong = Vec::new();
    for width in [1, 2, 4] {
        let [numbers, divisors]: [Vec<u32>; 2] = [
            unsigned.iter().map(|it| it.0).collect(),
            unsigned.iter().map(|it| it.1).collect(),
        ];
        let (count, dim) = line(COUNT / width);
        let [quotients, rests] = [(); 2].map(|()| client.empty(COUNT * 4));
        divide_each::launch::<u32>(
            &client,
            count.clone(),
            dim,
            width,
            argument(&buffer(&client, &numbers), COUNT),
            argument(&buffer(&client, &divisors), COUNT),
            argument(&quotients, COUNT),
            argument(&rests, COUNT),
        );
        let found = [quotients, rests].map(|handle| values(&client, handle));
        wrong.extend(wrong_divisions(&format!("u32 x {width}"), &unsigned, found));
        let [numbers, divisors]: [Vec<u32>; 2] = [
            signed.iter().map(|it| it.0 as u32).collect(),
            signed.iter().map(|it| it.1 as u32).collect(),
        ];
        let [quotients, rests] = [(); 2].map(|()| client.empty(COUNT * 4));
        divide_each::launch::<i32>(
            &client,
            count,
            dim,
            width,
            argument(&buffer(&client, &numbers), COUNT),
            argument(&buffer(&client, &divisors), COUNT),
            argument(&quotients, COUNT),
            argument(&rests, COUNT),
        );
        let found = [quotients, rests].map(|handle| {
            let words = values(&client, handle);
            words.into_iter().map(|word| word as i32).collect()
        });
        wrong.extend(wrong_divisions(&format!("i32 x {width}"), &signed, found));
    }
    let mut by_one = Vec::new();
    let mut found = [Vec::new(), Vec::new()];
    for (_, divisor) in &unsigned[..128] {
        const NUMBERS: usize = 1024;
        let near = |(at, (number, _)): (usize, &(u32, u32))| match at % 4 {
            0 => *number,
            back => (number / divisor * divisor).wrapping_sub(back as u32),
        };
        let numbers: Vec<u32> = unsigned[..NUMBERS].iter().enumerate().map(near).collect();
        let (count, dim) = line(NUMBERS);
        let [quotients, rests] = [(); 2].map(|()| client.empty(NUMBERS * 4));
        divide_by_one::launch(
            &client,
            count,
            dim,
            argument(&buffer(&client, &numbers), NUMBERS),
            argument(&quotients, NUMBERS),
            argument(&rests, NUMBERS),
            *divisor,
        );
        by_one.extend(numbers.iter().map(|number| (*number, *divisor)));
        found[0].extend(values(&client, quotients));
        found[1].extend(values(&client, rests));
    }
    wrong.extend(wrong_divisions("u32 by one divisor", &by_one, found));
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Divides `number`, a constant in the shader, by a scalar and by the same divisor from a buffer.
#[cube(launch)]
fn divide_constant(
    divisors: &[u32],
    quotients: &mut [u32],
    rests: &mut [u32],
    divisor: u32,
    place: u32,
    #[comptime] number: u32,
) {
    let slot = 2 * place as usize;
    let loaded = divisors[place as usize];
    quotients[slot] = number / divisor;
    rests[slot] = number % divisor;
    quotients[slot + 1] = number / loaded;
    rests[slot + 1] = number % loaded;
}

/// Like `divide_constant`, for signed numbers.
#[cube(launch)]
fn divide_signed_constant(
    divisors: &[i32],
    quotients: &mut [i32],
    rests: &mut [i32],
    divisor: i32,
    place: u32,
    #[comptime] number: i32,
) {
    let slot = 2 * place as usize;
    let loaded = divisors[place as usize];
    quotients[slot] = number / divisor;
    rests[slot] = number % divisor;
    quotients[slot + 1] = number / loaded;
    rests[slot + 1] = number % loaded;
}

/// Divides numbers from a buffer by a constant in the shader.
#[cube(launch)]
fn divide_by_constant(
    numbers: &[u32],
    quotients: &mut [u32],
    rests: &mut [u32],
    #[comptime] divisor: u32,
) {
    quotients[ABSOLUTE_POS] = numbers[ABSOLUTE_POS] / divisor;
    rests[ABSOLUTE_POS] = numbers[ABSOLUTE_POS] % divisor;
}

/// Calls `launch` for each of `divisors` with its place, the buffer of divisors, and two output
/// buffers that hold two words per divisor. Returns the first words of both outputs, then the
/// second ones.
fn divided_by_each(
    client: &Client,
    divisors: &[u32],
    launch: impl Fn(usize, BufferArg, [BufferArg; 2]),
) -> [[Vec<u32>; 2]; 2] {
    let length = 2 * divisors.len();
    let read = buffer(client, divisors);
    let written = [(); 2].map(|()| client.empty(length * 4));
    for place in 0..divisors.len() {
        let outputs = written.each_ref().map(|handle| argument(handle, length));
        launch(place, argument(&read, divisors.len()), outputs);
    }
    let written = written.map(|handle| values(client, handle));
    [0, 1].map(|from| {
        let every_other = |all: &Vec<u32>| all.iter().skip(from).step_by(2).copied().collect();
        written.each_ref().map(every_other)
    })
}

#[test]
fn constants_divide_as_on_the_cpu() {
    const COUNT: usize = 4096;
    const PLACES: [&str; 2] = ["a scalar", "a buffer"];
    const DIVISORS: [u32; 8] = [51, 83, 255, 256, 257, 65537, 1 << 24, i32::MAX as u32];
    let client = client();
    let one = || (CubeCount::new_single(), CubeDim::new_1d(1));
    let near = [0, 1, 2, 5, 128].into_iter().flat_map(|back| {
        [
            u32::MAX - back,
            i32::MAX as u32 - back,
            (1 << 24) + 3 - back,
        ]
    });
    let random = divisions(3).into_iter().map(|(number, _)| number);
    let numbers: Vec<u32> = near.chain(random).collect();
    let mut divisors: Vec<u32> = (1..=17).collect();
    divisors.extend(DIVISORS);
    let mut wrong = Vec::new();
    for number in numbers {
        let found = divided_by_each(&client, &divisors, |place, read, [quotients, rests]| {
            let ((count, dim), divisor) = (one(), divisors[place]);
            divide_constant::launch(
                &client,
                count,
                dim,
                read,
                quotients,
                rests,
                divisor,
                place as u32,
                number,
            );
        });
        for (from, found) in PLACES.into_iter().zip(found) {
            let divided: Vec<_> = divisors.iter().map(|divisor| (number, *divisor)).collect();
            wrong.extend(wrong_divisions(
                &format!("{number} by {from}"),
                &divided,
                found,
            ));
        }
        let number = number as i32;
        let found = divided_by_each(&client, &divisors, |place, read, [quotients, rests]| {
            let ((count, dim), divisor) = (one(), divisors[place] as i32);
            divide_signed_constant::launch(
                &client,
                count,
                dim,
                read,
                quotients,
                rests,
                divisor,
                place as u32,
                number,
            );
        });
        for (from, found) in PLACES.into_iter().zip(found) {
            let divided: Vec<_> = divisors.iter().map(|it| (number, *it as i32)).collect();
            let found = found.map(|words| words.into_iter().map(|word| word as i32).collect());
            wrong.extend(wrong_divisions(
                &format!("{number} by {from}"),
                &divided,
                found,
            ));
        }
    }
    for divisor in divisors {
        let near = |(at, (number, _)): (usize, (u32, u32))| match at % 4 {
            0 => number,
            back => (number / divisor * divisor).wrapping_sub(back as u32),
        };
        let numbers: Vec<u32> = divisions(COUNT).into_iter().enumerate().map(near).collect();
        let (count, dim) = line(COUNT);
        let written = [(); 2].map(|()| client.empty(COUNT * 4));
        let [quotients, rests] = written.each_ref().map(|handle| argument(handle, COUNT));
        let read = argument(&buffer(&client, &numbers), COUNT);
        divide_by_constant::launch(&client, count, dim, read, quotients, rests, divisor);
        let divided: Vec<_> = numbers.iter().map(|number| (*number, divisor)).collect();
        let found = written.map(|handle| values(&client, handle));
        wrong.extend(wrong_divisions(&format!("by {divisor}"), &divided, found));
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Subtracts two products in both orders. CubeCL fuses the first product with the subtraction.
#[cube(launch)]
fn differences_of_products<N: Size>(
    a: &[Vector<f32, N>],
    b: &[Vector<f32, N>],
    one: &[Vector<f32, N>],
    output: &mut [Vector<f32, N>],
) {
    output[0] = a[0] * a[0] - b[0] * one[0];
    output[1] = b[1] * one[1] - a[1] * a[1];
}

/// The square equals `rounded` if it is rounded before the subtraction, and differs if it is fused.
#[test]
fn the_same_product_is_fused_at_every_width() {
    let factor = 1.0 + 1.0 / 4096.0;
    let rounded: f32 = factor * factor;
    let client = client();
    let differences = |width: usize| {
        let length = 2 * width;
        let [a, b, one] = [factor, rounded, 1.0].map(|value| {
            let input = client.create_from_slice(f32::as_bytes(&vec![value; length]));
            argument(&input, length)
        });
        let output = client.empty(length * 4);
        differences_of_products::launch(
            &client,
            CubeCount::new_single(),
            CubeDim::new_1d(1),
            width,
            a,
            b,
            one,
            argument(&output, length),
        );
        let bytes = client.read_one(output);
        f32::from_bytes(&bytes.expect("the buffer should be written")).to_vec()
    };
    let alone = differences(1);
    // Here the square is the second product, so it is rounded on its own.
    assert_eq!(alone[1], 0.0, "{alone:?}");
    for width in [2, 4] {
        let expected: Vec<f32> = alone.iter().flat_map(|value| vec![*value; width]).collect();
        assert_eq!(
            differences(width),
            expected,
            "{width} lanes, and one gives {alone:?}"
        );
    }
}

#[test]
fn the_device_says_how_many_cubes_run() {
    let client = client();
    let input = buffer(&client, &[1; 40]);
    let output = buffer(&client, &[0; 40]);
    let count = buffer(&client, &[3, 2, 1]);
    double::launch(
        &client,
        CubeCount::Dynamic(count.binding()),
        CubeDim::new_1d(4),
        argument(&input, 40),
        argument(&output, 40),
    );
    let mut expected = vec![3; 24];
    expected.resize(40, 0);
    assert_eq!(values(&client, output), expected);
}

#[cube(launch)]
fn load_what_it_stored(data: &mut [u32], output: &mut [u32]) {
    data[ABSOLUTE_POS] = ABSOLUTE_POS as u32;
    output[ABSOLUTE_POS] = data[ABSOLUTE_POS] + data[(ABSOLUTE_POS + 1) % 4];
}

#[test]
fn a_load_reads_what_its_unit_stored_before_it() {
    let client = client();
    let output = buffer(&client, &[0; 5]);
    // Run a single unit, so that no other unit's store is loaded.
    load_what_it_stored::launch(
        &client,
        CubeCount::new_single(),
        CubeDim::new_single(),
        argument(&buffer(&client, &[7, 30, 40, 50]), 4),
        argument(&output, 5),
    );
    assert_eq!(values(&client, output), [30, 0, 0, 0, 0]);
}

#[cube(launch)]
fn sum_along(data: &mut [u32], length: u32) {
    let start = ABSOLUTE_POS as u32 * length;
    for at in 1..length {
        data[(start + at) as usize] += data[(start + at - 1) as usize];
    }
}

#[test]
fn an_iteration_reads_what_the_one_before_it_stored() {
    let client = client();
    for (units, length) in [(8, 4), (16, 50), (40, 300)] {
        let data = buffer(&client, &vec![1; units * length]);
        let (count, dim) = line(units);
        let bound = argument(&data, units * length);
        sum_along::launch(&client, count, dim, bound, length as u32);
        let expected: Vec<u32> = (0..units).flat_map(|_| 1..=length as u32).collect();
        assert_eq!(values(&client, data), expected, "{units} rows of {length}");
    }
}

#[cube(launch)]
fn store_until(limits: &[u32], output: &mut [u32]) {
    let mut at = 0u32;
    while at < limits[ABSOLUTE_POS] {
        output[limits[at as usize] as usize] = at;
        at += 1;
    }
}

#[test]
fn a_small_launch_stores_as_often_as_the_device_says() {
    let client = client();
    let numbers = [3, 0, 1, 2, 5, 4, 7, 6];
    let limits = buffer(&client, &numbers);
    let output = buffer(&client, &[99; 8]);
    let (count, dim) = line(8);
    store_until::launch(
        &client,
        count,
        dim,
        argument(&limits, 8),
        argument(&output, 8),
    );
    let mut expected = [99; 8];
    for limit in numbers {
        (0..limit).for_each(|at| expected[numbers[at as usize] as usize] = at);
    }
    assert_eq!(values(&client, output), expected);
}

#[test]
fn stores_only_the_device_counts_are_counted_first() {
    let client = client();
    let length = 1 << 16;
    let numbers: Vec<u32> = (0..length).map(|unit| unit * 40503 % 7).collect();
    let limits = buffer(&client, &numbers);
    let output = buffer(&client, &vec![99; length as usize]);
    let (count, dim) = line(length as usize);
    store_until::launch(
        &client,
        count,
        dim,
        argument(&limits, length as usize),
        argument(&output, length as usize),
    );
    let mut expected = vec![99; length as usize];
    for limit in &numbers {
        (0..*limit).for_each(|at| expected[numbers[at as usize] as usize] = at);
    }
    assert_eq!(values(&client, output), expected);
}

/// Stores as many consecutive words as `input` says, then loads one of them again.
#[cube(launch)]
fn fill_and_look(input: &[u32], output: &mut [u32], stride: u32) {
    let start = ABSOLUTE_POS as u32 * stride;
    let length = input[ABSOLUTE_POS];
    for at in 0..length {
        output[(start + at) as usize] = at * 3 + 1;
    }
    let seen = output[(start + length / 2) as usize];
    output[start as usize] = seen;
}

/// Returns the output of [`fill_and_look`] for runs of `lengths`, or the error if it is refused.
fn filled(lengths: &[u32], stride: u32) -> Result<Vec<u32>, String> {
    let client = client();
    let size = lengths.len() * stride as usize;
    let output = buffer(&client, &vec![7; size]);
    let (count, dim) = line(lengths.len());
    fill_and_look::launch(
        &client,
        count,
        dim,
        argument(&buffer(&client, lengths), lengths.len()),
        argument(&output, size),
        stride,
    );
    let bytes = client.read_one(output);
    let bytes = bytes.map_err(|error| format!("{error}"))?;
    Ok(u32::from_bytes(&bytes).to_vec())
}

#[test]
fn a_unit_loads_any_of_the_many_stores_it_made() {
    let (lengths, stride) = ([3, 0, 700, 3000, 8, 1, 90, 12], 4096);
    let mut expected = vec![7; lengths.len() * stride];
    for (length, run) in lengths.iter().zip(expected.chunks_mut(stride)) {
        (0..*length).for_each(|at| run[at as usize] = at * 3 + 1);
        run[0] = run[*length as usize / 2];
    }
    assert_eq!(filled(&lengths, stride as u32), Ok(expected));
}

/// Adds the element `lag` places back to each element of a unit's row, in a loop.
#[cube(launch)]
fn sum_behind(data: &mut [u32], length: u32, lag: u32) {
    let start = ABSOLUTE_POS as u32 * length;
    for at in 0..length {
        let place = start + at;
        if at >= lag {
            data[place as usize] += data[(place - lag) as usize] % 1009;
        }
    }
}

#[test]
fn an_iteration_reads_what_one_long_before_it_stored() {
    let client = client();
    let (units, length) = (6, 20);
    for lag in 1..4 {
        let numbers: Vec<u32> = (0..units * length).map(|at| at % 11).collect();
        let data = buffer(&client, &numbers);
        let (count, dim) = line(units as usize);
        let bound = argument(&data, numbers.len());
        sum_behind::launch(&client, count, dim, bound, length, lag);
        let mut expected = numbers;
        for row in expected.chunks_mut(length as usize) {
            for at in lag as usize..row.len() {
                row[at] += row[at - lag as usize] % 1009;
            }
        }
        assert_eq!(values(&client, data), expected, "{lag} behind");
    }
}

/// `written` and `read` may be the same buffer.
#[cube(launch)]
fn store_then_load(written: &mut [u32], read: &[u32], output: &mut [u32]) {
    let at = ABSOLUTE_POS;
    written[at] = at as u32 + 100;
    output[at] = read[at];
}

#[test]
fn a_unit_loads_what_it_stored_through_another_binding() {
    let client = client();
    let (count, dim) = line(8);
    let apart = [buffer(&client, &[0; 8]), buffer(&client, &[7; 8])];
    let shared = buffer(&client, &[7; 8]);
    let loaded = |[written, read]: [&Handle; 2]| {
        let output = client.empty(8 * 4);
        let bound = [written, read, &output].map(|handle| argument(handle, 8));
        let [written, read, output_argument] = bound;
        store_then_load::launch(&client, count.clone(), dim, written, read, output_argument);
        values(&client, output)
    };
    assert_eq!(loaded([&apart[0], &apart[1]]), [7; 8]);
    let stored: Vec<u32> = (100..108).collect();
    assert_eq!(loaded([&shared, &shared]), stored);
}

#[cube(launch)]
fn count_together(output: &mut [Atomic<Vector<u32, Const<2>>>]) {
    output[0].fetch_add(Vector::new(1));
}

#[test]
fn a_kernel_is_refused_by_name_and_the_next_launch_runs() {
    let client = client();
    let output = buffer(&client, &[0; 4]);
    let (count, dim) = line(4);
    count_together::launch(&client, count.clone(), dim, argument(&output, 4));
    let refusal = refusal(&client, output.clone());
    assert!(refusal.contains("atomics"), "{refusal}");
    double::launch(
        &client,
        count,
        dim,
        argument(&buffer(&client, &[2; 4]), 4),
        argument(&output, 4),
    );
    assert_eq!(values(&client, output), [5; 4]);
}

#[cube(launch)]
fn look_past_the_sign(input: &[u32], masked: &mut [u32], shifted: &mut [u32], scalar: u32) {
    let word = input[ABSOLUTE_POS];
    masked[ABSOLUTE_POS] = u32::min(word & 0x7fff_ffff, 1);
    shifted[ABSOLUTE_POS] = u32::cast_from(word << 1 != 0) + u32::cast_from(scalar << 1 != 0);
}

#[test]
fn a_small_number_is_not_zero_once_its_sign_is_gone() {
    let client = client();
    // Most of these are subnormal as floats, so a GPU may treat them as zero.
    let numbers = [
        0,
        1,
        2,
        0x007f_ffff,
        0x8000_0001,
        0x8000_0000,
        0x0080_0000,
        3,
    ];
    let input = buffer(&client, &numbers);
    let [masked, shifted] = [(); 2].map(|_| client.empty(numbers.len() * 4));
    let (count, dim) = line(numbers.len());
    look_past_the_sign::launch(
        &client,
        count,
        dim,
        argument(&input, numbers.len()),
        argument(&masked, numbers.len()),
        argument(&shifted, numbers.len()),
        1,
    );
    let expected = numbers.map(|number| u32::from(number << 1 != 0));
    assert_eq!(values(&client, masked), expected);
    assert_eq!(values(&client, shifted), expected.map(|is_set| is_set + 1));
}

#[cube(launch)]
fn overwrite_in_a_loop(output: &mut [u32]) {
    let mut last = 0u32;
    for _ in 0..3u32 {
        output[ABSOLUTE_POS * 3] = last;
        let most = u32::min(ABSOLUTE_POS_X, 2);
        let mut turn = 0u32;
        let mut is_running = true;
        while is_running {
            if turn >= most {
                is_running = false;
            }
            if is_running {
                turn += 1;
                output[ABSOLUTE_POS * 3] = 0;
            }
        }
        last = CUBE_POS_X;
    }
}

#[test]
#[ignore = "llvmpipe compiles the loop wrong for vectors of 256 bits; other drivers pass"]
fn an_inner_loop_runs_again_in_each_round() {
    let client = client();
    let output = buffer(&client, &[9; 12]);
    overwrite_in_a_loop::launch(
        &client,
        CubeCount::Static(2, 1, 1),
        CubeDim::new_1d(2),
        argument(&output, 12),
    );
    let first_words: Vec<u32> = values(&client, output).into_iter().step_by(3).collect();
    assert_eq!(first_words, [0; 4]);
}

/// Stores to an index, and up to an end, that are held in variables set by branches.
#[cube(launch)]
fn copy_through_variables(input: &[u32], output: &mut [u32], limit: u32, is_reversed: u32) {
    let end = RuntimeCell::<usize>::new(output.len());
    let is_skipped = RuntimeCell::<bool>::new(false);
    if output.len() > limit as usize {
        end.store(limit as usize);
    }
    if ABSOLUTE_POS >= end.read() {
        is_skipped.store(true);
    }
    if !is_skipped.read() {
        let place = RuntimeCell::<usize>::new(ABSOLUTE_POS);
        if is_reversed == 1 {
            place.store(end.read() - 1 - ABSOLUTE_POS);
        }
        output[place.read()] = input[ABSOLUTE_POS];
    }
}

#[test]
fn an_index_variables_hold_is_the_one_branches_set() {
    let client = client();
    let numbers: Vec<u32> = (0..1000).map(|index| index * 5 + 2).collect();
    for (unit_count, limit, is_reversed) in [
        (1000, 5000, 0),
        (1000, 5000, 1),
        (1000, 400, 1),
        (500, 0, 0),
        (1024, 1000, 1),
    ] {
        let input = buffer(&client, &numbers);
        let output = buffer(&client, &[7; 1000]);
        let (count, dim) = line(unit_count);
        copy_through_variables::launch(
            &client,
            count,
            dim,
            argument(&input, numbers.len()),
            argument(&output, numbers.len()),
            limit,
            is_reversed,
        );
        let end = (limit as usize).min(numbers.len());
        let mut expected = vec![7; 1000];
        for (unit, number) in numbers[..end.min(unit_count)].iter().enumerate() {
            let place = match is_reversed {
                1 => end - 1 - unit,
                _ => unit,
            };
            expected[place] = *number;
        }
        assert_eq!(values(&client, output), expected);
    }
}
