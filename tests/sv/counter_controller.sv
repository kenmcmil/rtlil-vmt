// counter_controller.sv

module counter_controller (
    input  logic       clk,
    input  logic       rst,
    input  logic       start,
    input  logic       stop,

    output logic [3:0] count,
    output logic       running
);

    logic [1:0] state;

    localparam IDLE    = 2'b00;
    localparam RUNNING = 2'b01;
    localparam DONE    = 2'b10;

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            count <= 4'd0;
        end else begin
            case (state)

                IDLE: begin
                    count <= 4'd0;
                    if (start)
                        state <= RUNNING;
                end

                RUNNING: begin
                    count <= count + 4'd1;

                    if (stop)
                        state <= DONE;
                end

                DONE: begin
                    state <= IDLE;
                end

                default: begin
                    state <= IDLE;
                end

            endcase
        end
    end

    assign running = (state == RUNNING);

endmodule // counter_controller
