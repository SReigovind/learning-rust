use std::io::{self, Write};

fn main(){
	let run = get_user_run();
	println!(" You played : {run}");
}

fn get_user_run() -> u8{
	loop{
		print!("Enter your run (1, 2, 3, 4, 6): ");
		io::stdout().flush().ok();

		let mut input = String::new();

		if io::stdin().read_line(&mut input).is_err(){
			print!("Failed to read input. Try again.");
			continue;
		}

		match input.trim().parse::<u8>(){
			Ok(run @ (1|2|3|4|6)) => break run,
			Ok(_) => println!("Invalid run, choose 1, 2, 3, 4, 6: "),
			Err(_) => println!("Enter a valid number: "),
		}
	}
}
